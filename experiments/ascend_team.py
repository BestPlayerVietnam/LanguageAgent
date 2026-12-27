"""Frozen Ascend run of the document-scoped team. One model per worker."""
import argparse
import json
import os
import subprocess
import sys
import time
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from experiments import term_team as team
from experiments.ascend_boundaries import CACHE_SHA, MODELS, VIEW_SHA, Runner, get_inputs, write
from experiments.ascend_extension import EXTRA, config, parse_devices, prepare
from experiments.ascend_fixed import GEMMA, fixed, file_list
from experiments.team_morph import BASE

MODELS5 = MODELS + EXTRA
SERIES = BASE / "p04-long"
FILES = ("experiments/term_team.py", "experiments/team_morph.py",
         "experiments/ascend_team.py", "experiments/team_score.py", "docs/term-team.md")


def settings(name):
    recipe = fixed(name) if name != EXTRA[1] else config(name, "mtp", 2)
    return dict(recipe, max_model_len=32768)


def fingerprints(name):
    return {f: sha256(Path(f).read_bytes()).hexdigest() for f in file_list(name) + FILES}


def validate(spec):
    engine = settings(spec["name"])
    assert spec["engine"] == engine and spec["name"] in MODELS5
    assert len(spec["devices"]) == engine["tensor_parallel_size"]
    assert spec["code"] == fingerprints(spec["name"])
    assert spec["inputs"] == [VIEW_SHA, CACHE_SHA, team.MORPH_SHA]
    assert spec["skills"] == {k: v[0] for k, v in team.skills().items()}
    assert spec["ouroboros"] == team.OURO_REV and spec["arms"] == list(team.ARMS)
    assert spec["seed"] == 42 and spec["temperature"] == 0 and not spec["thinking"]
    runtime = spec["runtime"]
    assert "FULL_DECODE_ONLY" in runtime["graph"] and runtime["compilation"] != "0"
    assert runtime["draft_tokens"] == engine.get("speculative_config", {}).get("num_speculative_tokens", 0)


def restore(folder, runner):
    for f in sorted((folder / "raw").glob("*.json")):
        rec = json.loads(f.read_bytes())
        q = {k: rec[k] for k in ("messages", "regex")}
        assert f.stem == team.b.digest([rec["id"], q])
        runner.answers[f.stem] = rec
        runner.serial = max(runner.serial, rec["batch"])


def run(runner, views, cache, forms):
    # Bound active structured-output grammars without changing a single query.
    def batch(requests):
        items = list(requests.items())
        response = {}
        for i in range(0, len(items), 36):
            response.update(runner.batch(dict(items[i:i+36])))
        return response

    for start in range(0, len(views), 4):
        rows = team.execute(views[start:start+4], cache, forms, batch)
        for i, row in enumerate(rows, start):
            p = runner.path / "rows" / f"{i:03d}.json"
            if p.exists():
                assert json.loads(p.read_bytes()) == row
            else:
                write(p, row)
        print("documents", start + len(rows), "of", len(views), "raw", len(runner.answers), flush=True)
    write(runner.path / "complete.json", dict(n=len(views), calls=len(runner.answers)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS5)
    parser.add_argument("devices")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    name = args.model
    devices = parse_devices(args.devices)
    engine = settings(name)
    assert len(devices) == engine["tensor_parallel_size"]
    source = Path(os.environ["LA_MODELS"]) / name
    raw = (source / "download.manifest.json").read_bytes()
    fingerprint = sha256(raw).hexdigest()
    assert (source / "VERIFIED").read_text().strip() == fingerprint
    assert json.loads(raw)["model"].split("/")[-1] == name
    if "speculative_config" in engine:
        weights = json.loads((source / "model.safetensors.index.json").read_bytes())
        assert any("mtp." in k for k in weights["weight_map"])
    views, cache = get_inputs()
    forms = team.morphology()
    assert set(forms) == {w for v in views for w in v["tokens"]}
    assert not any(s.casefold() in " ".join(v["tokens"]).casefold()
                   for v in views for s, _ in team.DEMOS)
    rev = subprocess.check_output(["git", "-C", str(team.OURO), "rev-parse", "HEAD"], text=True).strip()
    assert rev == team.OURO_REV
    assert not subprocess.check_output(["git", "-C", str(team.OURO), "status", "--porcelain",
                                        "--untracked-files=no"])
    spec = dict(name=name, devices=devices, engine=engine, manifest=fingerprint, ouroboros=rev,
                skills={k: v[0] for k, v in team.skills().items()}, arms=list(team.ARMS),
                packages={p: version(p) for p in ("vllm", "vllm-ascend", "torch-npu", "transformers")},
                code=fingerprints(name), seed=42, temperature=0, thinking=False,
                inputs=[VIEW_SHA, CACHE_SHA, team.MORPH_SHA])
    prepare(name, devices, "graph" if name == GEMMA else "mtp")
    path = SERIES / name
    assert not (path / "complete.json").exists()
    if args.resume:
        assert json.loads((path / "launch.json").read_bytes()) == spec
    else:
        path.mkdir(parents=True, exist_ok=False)
        write(path / "launch.json", spec)
    from vllm import LLM
    print("loading", name, devices, flush=True)
    t = time.monotonic()
    llm = LLM(model=str(source), **json.loads(json.dumps(engine)))
    cfg = llm.llm_engine.vllm_config
    spec["runtime"] = dict(graph=str(cfg.compilation_config.cudagraph_mode),
                           compilation=str(cfg.compilation_config.mode),
                           draft_tokens=getattr(cfg.speculative_config, "num_speculative_tokens", 0))
    validate(spec)
    protocol = path / "protocol.json"
    if protocol.exists():
        assert json.loads(protocol.read_bytes()) == spec
    else:
        write(protocol, spec)
    print("runtime", spec["runtime"], "startup", round(time.monotonic()-t, 2), flush=True)
    runner = Runner(path, llm)
    if args.resume:
        restore(path, runner)
    run(runner, views, cache, forms)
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
