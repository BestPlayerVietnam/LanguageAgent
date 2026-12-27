"""Local-only Ascend inference. Immutable per-batch logs, restart by query hash."""
import argparse
import gzip
import json
import os
import sys
import time
from hashlib import sha256
from pathlib import Path
from importlib.metadata import version

from experiments.ascend_team import (
    MODELS5, GEMMA, SERIES as PARENT, get_inputs, settings, validate as validate_parent,
    parse_devices, prepare,
)
from experiments.term_team import morphology
from . import protocol as p

SERIES = PARENT.parent / "p05"
MAX_OUT = 8192
BATCH = 36


def raw_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    files = [Path("docs/term-v2.md")]
    for name in ("term_v2", "ssda_upstream"):
        files.extend(sorted((Path("experiments")/name).glob("*.py")))
    files += [Path("experiments/ssda_upstream")/n for n in ("origin.json", "LICENSE")]
    return {f.as_posix(): raw_hash(f) for f in files}


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    if path.suffix == ".gz":
        raw = gzip.compress(raw, compresslevel=2, mtime=0)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Different content at {path}")
        return
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_bytes(raw)
    tmp.replace(path)


def check_parent(name):
    folder = PARENT / name
    spec = read(folder/"protocol.json")
    validate_parent(spec)
    if (spec["name"] != name or read(folder/"complete.json")["n"] != 79
            or not (PARENT/"scores.json").is_file()):
        raise RuntimeError("Wait for the complete, audited parent study")
    return spec


def config(name):
    return dict(settings(name), structured_outputs_config={"backend": "xgrammar"})


def descriptor(name, devices):
    parent = check_parent(name)
    return dict(name=name, devices=devices, engine=config(name), manifest=parent["manifest"],
                parent=raw_hash(PARENT/name/"protocol.json"), arms=list(p.ARMS),
                parent_scores=raw_hash(PARENT/"scores.json"), inputs=parent["inputs"],
                packages={k: version(k) for k in (*parent["packages"], "xgrammar")},
                code=sources(), temperature=0, seed=42, max_output=MAX_OUT, thinking=False)


def checked(name, spec, *, local=False):
    if spec["name"] != name or spec["code"] != sources() or spec["engine"] != config(name):
        raise ValueError("Source, recipe or model mismatch")
    if len(spec["devices"]) != settings(name)["tensor_parallel_size"]:
        raise ValueError("Device count mismatch")
    runtime = spec["runtime"]
    draft = settings(name).get("speculative_config", {}).get("num_speculative_tokens", 0)
    assert (runtime["draft_tokens"] == draft and "FULL_DECODE_ONLY" in runtime["graph"]
            and runtime["compilation"] != "0" and runtime["backend"] == "xgrammar")
    if not local:
        assert {k: v for k, v in spec.items() if k != "runtime"} == descriptor(name, spec["devices"])


class Ledger:
    def __init__(self, path, llm=None):
        self.path, self.llm = path, llm
        self.records, self.used = {}, set()
        files = sorted(path.glob("*.json.gz"))
        self.index = len(files)
        for i, f in enumerate(files):
            assert f.name == f"{i:04d}.json.gz"
            block = json.loads(gzip.decompress(f.read_bytes()))
            for ref, rec in block.items():
                assert ref not in self.records and rec["batch"] == i
                self.records[ref] = rec

    def batch(self, uid, queries):
        need = {k: q for k, q in queries.items() if k not in self.records}
        if need and self.llm is None:
            raise ValueError("Missing raw reply")
        items = list(need.items())
        for i in range(0, len(items), BATCH):
            self.generate(uid, items[i:i+BATCH])
        for ref, q in queries.items():
            r = self.records[ref]
            assert ref == p.digest([uid, q]) and uid == r["id"]
            assert r["prompt_tokens"] > 0 and 0 <= r["tokens"] <= MAX_OUT
            assert set(r) == set(q) | {"id", "output", "finish", "prompt_tokens", "tokens", "batch"}
        self.used.update(queries)
        return {k: self.records[k] for k in queries}

    def generate(self, uid, items):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        params = [SamplingParams(temperature=0, seed=42, max_tokens=MAX_OUT,
                    structured_outputs=StructuredOutputsParams(**{
                        k: q[k] for k in ("grammar", "regex") if k in q}))
                  for _, q in items]
        start = time.monotonic()
        out = self.llm.chat([q["messages"] for _, q in items], sampling_params=params,
                            chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        block = {}
        for (ref, q), result in zip(items, out, strict=True):
            answer, = result.outputs
            if result.prompt_token_ids is None or answer.finish_reason not in ("stop", "length"):
                raise RuntimeError("Infrastructure failure during inference")
            block[ref] = dict(**q, id=uid, output=answer.text, finish=answer.finish_reason,
                              prompt_tokens=len(result.prompt_token_ids), tokens=len(answer.token_ids),
                              batch=self.index)
        save(self.path / f"{self.index:04d}.json.gz", block)
        self.records.update(block)
        self.index += 1
        print("batch", self.path.name, self.index, "unique", len(block),
              "seconds", round(time.monotonic()-start, 2), flush=True)


def run_one(name, i, v, cache, forms, llm=None):
    base = SERIES / name
    ledger = Ledger(base / "raw" / f"{i:03d}", llm)
    upstream = {}
    def get(ref):
        upstream[ref] = read(PARENT/name/"raw"/(ref+".json"))
        return upstream[ref]
    row = p.execute(v, cache, forms, get, ledger.batch)
    if ledger.used != set(ledger.records):
        raise ValueError("Orphan replies")
    if llm is not None:
        save(base/"rows"/f"{i:03d}.json", row)
    elif read(base/"rows"/f"{i:03d}.json") != row:
        raise ValueError("Replay mismatch")
    return row, {**upstream, **ledger.records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS5)
    parser.add_argument("devices")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    name, devices = args.model, parse_devices(args.devices)
    spec = descriptor(name, devices)
    assert len(devices) == spec["engine"]["tensor_parallel_size"]
    source = Path(os.environ["LA_MODELS"]) / name
    assert raw_hash(source/"download.manifest.json") == spec["manifest"]
    assert (source/"VERIFIED").read_text().strip() == spec["manifest"]
    assert all(spec["packages"][k] == v for k, v in check_parent(name)["packages"].items())
    views, cache = get_inputs()
    forms = morphology()
    assert len(p.v1.skills()) == 6
    folder = SERIES/name
    if (folder/"complete.json").exists():
        raise FileExistsError("Already complete")
    prepare(name, devices, "graph" if name == GEMMA else "mtp")
    folder.mkdir(parents=True, exist_ok=args.resume)
    save(folder/"launch.json", spec)
    from vllm import LLM
    print("loading", name, devices, flush=True)
    llm = LLM(model=str(source), **json.loads(json.dumps(spec["engine"])))
    cfg = llm.llm_engine.vllm_config
    spec["runtime"] = dict(graph=str(cfg.compilation_config.cudagraph_mode),
                           compilation=str(cfg.compilation_config.mode),
                           backend=cfg.structured_outputs_config.backend,
                           draft_tokens=getattr(cfg.speculative_config, "num_speculative_tokens", 0))
    checked(name, spec)
    save(folder/"protocol.json", spec)
    print("runtime", spec["runtime"], flush=True)
    calls = errors = 0
    for i, v in enumerate(views):
        row, _ = run_one(name, i, v, cache, forms, llm)
        calls += row.get("calls", 0)
        errors += len(row["failed"])
        print("documents", i+1, "of", len(views), "calls", calls, "failed arms", errors, flush=True)
    save(folder/"complete.json", dict(n=len(views), calls=calls, errors=errors))
    print("DONE", name, flush=True)


if __name__ == "__main__" and sys.argv[1:2] == [GEMMA]:
    os.environ["LA_GEMMA_BF16"] = "1"
if __name__ in ("__main__", "__mp_main__") and os.environ.get("LA_GEMMA_BF16") == "1":
    from experiments.ascend_gemma import GemmaFinder, MODULE, ATTN
    if MODULE in sys.modules or ATTN in sys.modules:
        raise RuntimeError("Gemma guard must be installed before importing Ascend")
    sys.meta_path.insert(0, GemmaFinder())

if __name__ == "__main__":
    main()
