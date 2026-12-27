"""V3 offline Ascend worker. Synthetic smoke has independent inputs and storage."""
import argparse
import json
import os
import sys
from pathlib import Path
from importlib.metadata import version

from experiments.term_v2 import run as v2
from experiments.term_v2.queue import network
from experiments.term_v2.spans import catalog
from . import study

MODELS = v2.MODELS5
ROOT = v2.SERIES.parent
SERIES = {"pool": ROOT / "p06", "no_klan": ROOT / "p06-no-klan"}
SMOKE = ROOT / "smoke-v3"
save, read = v2.save, v2.read


def sources():
    files = sorted(Path("experiments/term_v3").glob("*.py")) + [
        Path("docs/term-v3.md"), Path("docs/term-v3-memory.md"),
        Path("experiments/team_score.py"), Path("experiments/ascend_team.py"),
    ]
    return v2.sources() | {f.as_posix(): v2.raw_hash(f) for f in files}


def descriptor(name, devices, pool, smoke=False):
    source = Path(os.environ["LA_MODELS"]) / name
    fp = v2.raw_hash(source / "download.manifest.json")
    if (source / "VERIFIED").read_text().strip() != fp:
        raise ValueError("Unverified model")
    parent = read(v2.PARENT / name / "protocol.json")
    v2.validate_parent(parent)
    if smoke:
        # A synthetic probe may borrow only this study's already allocated
        # devices. prepare() still verifies physical idleness before loading.
        from experiments.term_v2.queue import devices as assignments
        reserved = {d for cards in assignments().values() for d in cards}
        if not set(devices) <= reserved or len({d // 2 for d in devices}) != len(devices):
            raise ValueError("Probe outside assigned physical cards")
    if ((not smoke and devices != parent["devices"]) or parent["manifest"] != fp or
            name != parent["name"] or len(devices) != v2.settings(name)["tensor_parallel_size"]):
        raise ValueError("Wrong model or assigned chips")
    packages = {p: version(p) for p in (*parent["packages"], "xgrammar")}
    if any(packages[k] != v for k, v in parent["packages"].items()):
        raise ValueError("Runtime package drift")
    spec = dict(name=name, devices=devices, pool=pool, smoke=smoke, code=sources(),
                manifest=fp, packages=packages, engine=v2.config(name), temperature=0,
                seed=42, thinking=False, max_output=v2.MAX_OUT, batch=v2.BATCH,
                arms=[study.key(*a) for a in study.arms(pool)])
    if not smoke:
        if not (v2.SERIES / "scores.json").is_file():
            raise RuntimeError("Wait for the V2 audit")
        previous = v2.descriptor(name, devices)
        if previous["packages"] != packages:
            raise ValueError("Package drift")
        spec["inputs"] = previous["inputs"]
        spec["parent"] = previous["parent"]
        spec["parent_audit"] = previous["parent_scores"]
        spec["v2_audit"] = v2.raw_hash(v2.SERIES / "scores.json")
    return spec


def runtime(llm, spec):
    cfg = llm.llm_engine.vllm_config
    result = dict(graph=str(cfg.compilation_config.cudagraph_mode),
                  compilation=str(cfg.compilation_config.mode),
                  backend=cfg.structured_outputs_config.backend,
                  draft_tokens=getattr(cfg.speculative_config, "num_speculative_tokens", 0))
    check_runtime(result, spec)
    return result


def check_runtime(result, spec):
    expected = spec["engine"].get("speculative_config", {}).get("num_speculative_tokens", 0)
    if ("FULL_DECODE_ONLY" not in result["graph"] or result["compilation"] == "0"
            or result["backend"] != "xgrammar" or result["draft_tokens"] != expected):
        raise ValueError(f"Unexpected Ascend profile {result}")


def run_one(base, name, i, view, cache, pool, llm=None):
    ledger = v2.Ledger(base / "raw" / f"{i:03d}", llm)
    upstream = {}

    def get(ref):
        upstream[ref] = read(v2.PARENT / name / "raw" / (ref + ".json"))
        return upstream[ref]

    row = study.execute(view, cache, get, ledger.batch, pool=pool)
    parent = read(v2.PARENT / name / "rows" / f"{i:03d}.json")
    if row["seeds"] != parent["refs"]["full"][:2] or parent["id"] != row["id"]:
        raise ValueError("Upstream drafts differ")
    if ledger.used != set(ledger.records):
        raise ValueError("Orphan replies")
    path = base / "rows" / f"{i:03d}.json"
    if llm is not None:
        save(path, row)
    elif row != read(path):
        raise ValueError("Replay mismatch")
    return row, {**upstream, **ledger.records}


def synthetic():
    view = {"id": "smoke-only", "tokens": "Люменитовый затвор фларонной камеры стабилизирует квазитуман .".split()}
    return view, catalog(view, [(0, 2), (5, 6)], [(1, 3)], [(2, 4), (0, 2)])


def smoke_test(folder, llm):
    view, groups = synthetic()
    ledger = v2.Ledger(folder / "raw", llm)
    row = study.run_groups(view, groups, ledger.batch)
    if row["failed"] or row["length_checks"] != 8 * len(groups):
        raise RuntimeError(f"Synthetic run failed: {row['failed']}")
    if any(rec["finish"] != "stop" for rec in ledger.records.values()):
        raise RuntimeError("Incomplete diagnostic reply")
    save(folder / "row.json", row)
    replay = v2.Ledger(folder / "raw")
    if (study.run_groups(view, groups, replay.batch) != read(folder / "row.json")
            or replay.used != set(replay.records)):
        raise RuntimeError("Synthetic replay failed")
    return dict(synthetic=True, calls=row["calls"], checks=row["length_checks"],
                arms=len(row["pred"]), replay=True)


def worker(args):
    name, devices = args.model, v2.parse_devices(args.devices)
    pool = args.pool
    if args.smoke and pool != "pool":
        raise ValueError("Smoke uses the full synthetic catalog")
    spec = descriptor(name, devices, pool, args.smoke)
    folder = (SMOKE if args.smoke else SERIES[pool]) / name
    if (folder / "complete.json").exists():
        raise FileExistsError("Already complete")
    if len(devices) > 1:
        os.environ.update(network())
    v2.prepare(name, devices, "graph" if name == v2.GEMMA else "mtp")
    folder.mkdir(parents=True, exist_ok=args.resume)
    save(folder / "launch.json", spec)
    from vllm import LLM
    source = Path(os.environ["LA_MODELS"]) / name
    llm = LLM(model=str(source), **json.loads(json.dumps(spec["engine"])))
    try:
        spec["runtime"] = runtime(llm, spec)
        save(folder / "protocol.json", spec)
        print("runtime", spec["runtime"], flush=True)
        if args.smoke:
            result = smoke_test(folder, llm)
        else:
            views, cache = v2.get_inputs()
            result = dict(n=0, calls=0, errors=0, checks=0)
            for i, view in enumerate(views):
                row, _ = run_one(folder, name, i, view, cache, pool, llm)
                result["n"] += 1
                result["calls"] += row["calls"]
                result["errors"] += len(row["failed"])
                result["checks"] += row["length_checks"]
                print("progress", result, flush=True)
    finally:
        # Explicit teardown before Python waits on its multiprocessing children.
        llm.llm_engine.engine_core.shutdown(timeout=30)
    save(folder / "complete.json", result)
    print("DONE", name, result, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("devices")
    parser.add_argument("--pool", choices=SERIES, default="pool")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    worker(args)


if __name__ == "__main__" and sys.argv[1:2] == [v2.GEMMA]:
    os.environ["LA_GEMMA_BF16"] = "1"
if __name__ in ("__main__", "__mp_main__") and os.environ.get("LA_GEMMA_BF16") == "1":
    from experiments.ascend_gemma import GemmaFinder, MODULE, ATTN
    if MODULE in sys.modules or ATTN in sys.modules:
        raise RuntimeError("Gemma guard must be installed before importing Ascend")
    sys.meta_path.insert(0, GemmaFinder())

if __name__ == "__main__":
    main()
