"""V3-BIO workers generate native editor replies only, in a separate directory."""
import argparse
import os
import sys
import json
from pathlib import Path

from experiments.term_v3 import run as source, study as original
from experiments.term_v2 import queue
from . import study

MODELS = source.MODELS
PARENT = source.SERIES["pool"]
SERIES = source.ROOT / "p07-bio"
LOG = queue.LOG
STATE = LOG / "p07-bio-state.json"
REGISTRATION = LOG / "p07-bio-registration.json"
ID_REGISTRATION = LOG / "p06-registration.json"
read, save, sha = source.read, source.save, source.v2.raw_hash


def sources():
    files = sorted(Path("experiments/term_v3_bio").glob("*.py")) + [Path("docs/term-v3-bio.md")]
    return source.sources() | {f.as_posix(): sha(f) for f in files}


def registration():
    id_plan = read(ID_REGISTRATION)
    if (source.sources() != id_plan["code"] or id_plan["arms"] != list(study.KEYS)
            or len(study.KEYS) != 66 or id_plan["pool"] != "pool"
            or queue.devices() != id_plan["devices"]):
        raise ValueError("ID registration changed")
    for m in MODELS:
        if source.v2.descriptor(m, id_plan["devices"][m]) != id_plan["parents"][m]:
            raise ValueError("Deployment differs from the frozen ID parent")
    return dict(code=sources(), id_registration=sha(ID_REGISTRATION),
                devices=id_plan["devices"], arms=list(study.KEYS), pool="pool", encoding="IOB2")


def descriptor(model):
    reg = registration()
    if reg != read(REGISTRATION):
        raise ValueError("BIO registration changed")
    parent = PARENT / model
    spec = source.descriptor(model, reg["devices"][model], "pool")
    protocol = read(parent / "protocol.json")
    if (spec != read(parent / "launch.json")
            or protocol != spec | {"runtime": protocol["runtime"]}
            or read(parent / "complete.json")["n"] != 79):
        raise ValueError("Invalid or partial ID run")
    source.check_runtime(protocol["runtime"], spec)
    return dict(registration=sha(REGISTRATION), model=model, id_spec=spec,
                runtime=protocol["runtime"], id_audit=sha(PARENT / "scores.json"),
                id_protocol=sha(parent / "protocol.json"))


def execute(model, idx, view, cache, llm=None):
    """Always replay the immutable ID ledger. Only then derive its paired prompts."""
    base = SERIES / model
    parent, raw = source.run_one(PARENT/model, model, idx, view, cache, "pool")
    refs, grids = original.prepare(view, cache, raw.__getitem__)
    if grids is None or refs != parent["seeds"]:
        raise ValueError("Unmatched input drafts")
    ledger = source.v2.Ledger(base / "raw" / f"{idx:03d}", llm)
    row, records = study.paired(view, grids["pool"], parent, raw, ledger.batch)
    row["source_row"] = sha(PARENT / model / "rows" / f"{idx:03d}.json")
    if ledger.used != set(ledger.records) or len(ledger.records) != row["calls"]:
        raise ValueError("Missing or orphan editor replies")
    path = base / "rows" / f"{idx:03d}.json"
    if llm is not None:
        save(path, row)
    elif read(path) != row:
        raise ValueError("BIO replay mismatch")
    return row, records, parent, ledger.records


def empty():
    return dict(n=0, calls=0, errors=0, checks=0, matched=0)


def update(result, row):
    result["n"] += 1
    result["calls"] += row["calls"]
    result["errors"] += len(row["failed"])
    result["checks"] += row["length_checks"]
    result["matched"] += row["matched"]


def worker(model, resume):
    base = SERIES / model
    spec = descriptor(model)
    settings = spec["id_spec"]
    devices = settings["devices"]
    if (base/"complete.json").exists():
        raise FileExistsError("Already complete")
    if len(devices) > 1:
        os.environ.update(queue.network())
    source.v2.prepare(model, devices, "graph" if model == source.v2.GEMMA else "mtp")
    base.mkdir(exist_ok=resume, parents=True)
    save(base/"launch.json", spec)
    from vllm import LLM
    weights = Path(os.environ["LA_MODELS"]) / model
    llm = LLM(model=str(weights), **json.loads(json.dumps(settings["engine"])))
    try:
        actual = source.runtime(llm, settings)
        if actual != spec["runtime"]:
            raise ValueError("BIO runtime differs from ID")
        save(base/"protocol.json", spec | {"observed": actual})
        print("runtime", actual, flush=True)
        views, cache = source.v2.get_inputs()
        result = empty()
        for idx, view in enumerate(views):
            row, _, _, _ = execute(model, idx, view, cache, llm)
            update(result, row)
            print("progress", model, result, flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)
    save(base/"complete.json", result)
    print("DONE", model, result, flush=True)


if __name__ == "__main__" and sys.argv[1:2] == [source.v2.GEMMA]:
    os.environ["LA_GEMMA_BF16"] = "1"
if __name__ in ("__main__", "__mp_main__") and os.environ.get("LA_GEMMA_BF16") == "1":
    from experiments.ascend_gemma import GemmaFinder, MODULE, ATTN
    if MODULE in sys.modules or ATTN in sys.modules:
        raise RuntimeError("Gemma guard must precede Ascend")
    sys.meta_path.insert(0, GemmaFinder())

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    worker(args.model, args.resume)
