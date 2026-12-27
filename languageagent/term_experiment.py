"""Fit on development data, freeze every policy, then open both held-out datasets."""

import argparse
import io
import json
import os
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext, redirect_stdout
from functools import cache
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .aflow import load_aflow
from .budget import count
from .corpus import digest, read, save, split
from .engine import load_loop
from .evidence import Toolbox, fingerprint
from .klan import morphology_sources
from .optimize import base, gepa_search
from .paired_bootstrap import confidence_level
from .task import public
from .term_aflow import optimize_pair
from .term_audit import check_scores, seal, verify_execution
from .term_mutators import (
    SELF,
    SERIES,
    TEACHER,
    cell_key,
    cells,
    check_roles,
    endpoints,
    identities,
)
from .term_report import compare_mutators, summarize
from .term_transport import FREQUENCY_PENALTY, Transport, check_routes, local_routes
from .terms import (
    HIDDEN,
    SOURCE,
    TARGETS,
    SearchEngine,
    diagnostics,
    evaluate,
    graphs,
    selection,
)
from .tool_study import DIRECT, contrast
from .workflow import load_workflow

ROOT = Path(__file__).resolve().parents[1]
LAB = "external/inscriptor/fold-text_797561"
# Ordered document identifiers and partition digests from the pinned Windows converters.
PARTITIONS = {
    "ruserrc": "40b6a72d56ce12fd59832ed9add6ed296008b8bfc11486dda447646c01a9fe20",
    "inscriptor": "b55e729f7250b8304df4c8944d33864d7375248a248d13ee243c633101770213",
}


def manifest(folder, name):
    m = read(folder / "manifest.json")
    parts = m["splits"]
    identity = fingerprint({k: [v["ids"], v["sha256"]] for k, v in parts.items()})
    if identity != PARTITIONS[name] or m.get("dataset", "ruserrc") != name:
        raise ValueError(f"Unexpected {name} partition. Rebuild the pinned data.")
    if name == "inscriptor" and m["assignment"]["test"] != "text_797561":
        raise ValueError("Incorrect lab article")
    return {"identity": identity, "source": m["sha256"], "splits": parts}


def disjoint(*groups):
    ids, texts = set(), set()
    for docs in groups:
        if not docs:
            raise ValueError("Empty data partition")
        for doc in docs:
            text = " ".join(
                unicodedata.normalize("NFKC", " ".join(doc["tokens"]))
                .casefold()
                .split()
            )
            if doc["id"] in ids or text in texts or not doc.get("ner_ok", True):
                raise ValueError("Overlapping or incomplete documents")
            texts.add(text)
            ids.add(doc["id"])


def config_plan(cfg, pilot):
    models = cfg["models"]
    if set(cfg) != {
        "models",
        "teacher",
        "small",
        "large",
        "primary",
        "seeds",
        "steps",
        "inner_validation",
        "aflow_steps",
        "bootstrap",
        "pilot",
    }:
        raise ValueError("Use a paired-terms-v7 study profile")
    if (
        not isinstance(cfg["teacher"], str)
        or not re.fullmatch(r"[\w.-]+/[\w.:-]+", cfg["teacher"])
        or cfg["teacher"] in models.values()
        or TEACHER in models
        or any(not re.fullmatch(r"[a-zA-Z0-9_]+", key) for key in models)
    ):
        raise ValueError("Use a distinct external teacher and unique target roles")
    small, large = cfg["small"], cfg["large"]
    if (
        len(small) != 3
        or len(large) != 2
        or len(set(small + large)) != 5
        or set(models) != set(small + large)
        or cfg["primary"] not in small
        or len(set(models.values())) != 5
        or not all(isinstance(m, str) and m.strip() for m in models.values())
    ):
        raise ValueError("Specify three small and two large distinct models")
    if not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("Duplicate or missing seeds")
    for seed in cfg["seeds"]:
        count(seed, "seed")
    confidence_level(cfg["bootstrap"]["confidence"])
    count(cfg["bootstrap"]["replicates"], "replicates", 1)
    count(cfg["bootstrap"]["seed"], "bootstrap seed")
    short = cfg["pilot"]
    for key in ("train", "validation", "application"):
        count(short[key], key, 1)
    seeds = cfg["seeds"][:1] if pilot else cfg["seeds"]
    steps = count(short["steps"] if pilot else cfg["steps"], "steps", 1)
    options = short if pilot else cfg
    return seeds, {
        "steps": steps,
        "inner_validation": count(options["inner_validation"], "inner validation", 1),
        "aflow_steps": count(options["aflow_steps"], "AFlow steps", 1),
        "aflow_ties": "earliest_maximum",
        "primary_harness": "ours_minus_ouroboros",
        "native_context": "one_turn_empty_registry_normalized_utc",
        "model_seed_pairs": len(models) * len(seeds),
        "search_cells": len(models) * len(seeds) * len(SERIES),
        "primary_series": SELF,
        "secondary_series": TEACHER,
        "objective": "mean_document_f1",
        "ties": "all",
        "evaluation": "exact_span_micro_f1",
        "comparisons": [[a, b] for a in small for b in large],
    }


def locked_json(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"Protected artifact changed: {path.name}")
    else:
        save(path, obj)


@contextmanager
def exclusive(folder, resume):
    folder.mkdir(parents=True, exist_ok=resume)
    if resume and (
        not (folder / "protocol.json").is_file() or (folder / "complete.json").exists()
    ):
        raise ValueError("Only an incomplete recorded run can resume")
    lock = folder / "active.lock"
    with lock.open("x") as handle:
        handle.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink()


def provenance(klan):
    files = [
        *sorted((ROOT / "languageagent").glob("*.py")),
        ROOT / "languageagent/router.ps1",
        ROOT / "requirements.lock",
        ROOT / "modules/critic/qa_step.py",
    ]
    return {
        "code": {f.relative_to(ROOT).as_posix(): digest(f.read_bytes()) for f in files},
        "gepa": version("gepa"),
        "sources": read(ROOT / "configs/upstream.json"),
        "morphology": {**morphology_sources(), "cli_sha256": digest(klan.read_bytes())},
    }


def register_test(root, folder, identity, lock):
    """Protect first contact with a partition across all CLI profiles and backends."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / ("test-" + identity + ".json")
    record = {"run": str(folder.resolve()), "frozen": fingerprint(lock)}
    try:
        with path.open("x", encoding="utf8") as f:
            json.dump(record, f)
    except FileExistsError:
        if read(path) != record:
            raise ValueError(
                "This holdout was already opened. Resume the recorded run. A fresh confirmatory study needs independent data."
            )


def run(
    data,
    folder,
    klan,
    config,
    *,
    paid=False,
    pilot=False,
    resume=False,
    local=False,
    workers=1,
    registry=None,
):
    if type(workers) is not int or workers < 1:
        raise ValueError("The number of workers must be a positive integer")
    if paid and local:
        raise ValueError("Select a single inference backend")
    fixture = not (paid or local)
    seeds, design = config_plan(config, pilot)
    if os.getenv("LANGUAGEAGENT_LEMMATIZER") != "pymorphy2":
        raise ValueError("Terms require the pinned pymorphy2 profile")
    if paid and not os.getenv("ROUTERAI_API_KEY"):
        raise RuntimeError("ROUTERAI_API_KEY missing")
    runtime = load_workflow(ROOT / "modules/ouroboros")
    native = load_loop(ROOT / "modules/ouroboros")
    aflow = load_aflow()
    lab = data / LAB
    sources = {"ruserrc": manifest(data, "ruserrc")}
    if not pilot:
        sources["inscriptor"] = manifest(lab, "inscriptor")
    if registry is not None and not (pilot or fixture):
        marker = registry / ("test-" + sources["ruserrc"]["identity"] + ".json")
        if marker.exists() and (
            not resume or read(marker)["run"] != str(folder.resolve())
        ):
            raise ValueError(
                "This test has already been opened. Use -Resume for the original run."
            )
    train = split(data, "train", "ner")
    rehearsal = pilot or fixture
    if rehearsal:
        short = config["pilot"]
        a, b = short["train"], short["validation"]
        c = short["application"]
        if a + b + c > len(train):
            raise ValueError("Pilot must fit in training data")
        train, val, demo = train[:a], train[a : a + b], train[a + b : a + b + c]
        disjoint(train, val, demo)
    else:
        val = split(data, "val", "ner")
        disjoint(train, val)
    # The pinned train order is SHA-256 based, independent of labels and optimizer seeds.
    n = config["pilot"]["inner_validation"] if rehearsal else design["inner_validation"]
    if not 0 < n < len(train):
        raise ValueError("Empty optimization or inner validation group")
    train, inner = train[:-n], train[-n:]
    disjoint(train, inner, val, *([demo] if rehearsal else []))
    if rehearsal:
        design.update(inner_validation=n, aflow_steps=config["pilot"]["aflow_steps"])
    routes = (
        check_routes(config)
        if paid
        else local_routes(config)
        if local
        else {role: None for role in endpoints(config)}
    )
    if not fixture and {k: v["model"] for k, v in routes.items()} != endpoints(config):
        raise ValueError("Target or proposer route changed")
    protocol = {
        "protocol": "paired-terms-v7",
        "decoding": {"temperature": 0, "frequency_penalty": FREQUENCY_PENALTY},
        "fixture": fixture,
        "pilot": pilot,
        "workers": workers,
        "format": "compact_integer_pairs_v1",
        "config": config,
        "routes": routes,
        "inputs": sources,
        "versions": provenance(klan),
        "design": design,
        "seeds": seeds,
        "no_holdout": rehearsal,
        "train": [d["id"] for d in train],
        "gepa_validation": [d["id"] for d in inner],
        "aflow": aflow.provenance(),
        "validation": [d["id"] for d in val],
        "application": [d["id"] for d in demo]
        if rehearsal
        else sources["ruserrc"]["splits"]["test"]["ids"],
        "graphs": {k: g.as_dict() for k, g in graphs(pilot).items()},
        "base": base("ner"),
        "transfer_instruction": None if pilot else TARGETS["inscriptor"],
    }
    observe = observer(klan)
    # Exercise the exact local morphology path before any inference requests.
    observe(SOURCE, public(train[0], "ner"))
    print(
        "Run directory:",
        folder,
        "model/seed pairs:",
        design["model_seed_pairs"],
        "workers:",
        workers,
        "search cells:",
        design["search_cells"],
        flush=True,
    )
    with exclusive(folder, resume):
        locked_json(folder / "protocol.json", protocol)
        attempt = folder / ("attempt-" + uuid4().hex[:12])
        attempt.mkdir()
        try:
            return execute(
                data,
                folder,
                attempt,
                protocol,
                train,
                inner,
                native,
                aflow,
                registry,
                val,
                demo if rehearsal else None,
                runtime,
                observe,
                klan,
            )
        except BaseException as exc:
            save(attempt / "incomplete.json", {"error": type(exc).__name__})
            raise


def observer(klan):
    box = Toolbox(klan=klan)

    @cache
    def analyze(uid, tokens):
        return box(SOURCE, {"id": uid, "tokens": list(tokens)})

    def observe(source, view):
        if source != SOURCE or set(view) != {"id", "tokens"}:
            raise ValueError("Only public tokens may be passed to KLAN")
        return analyze(view["id"], tuple(view["tokens"]))

    return observe


@cache
def worker_runtime(klan):
    # Ouroboros imports and GEPA output redirection stay process-local.
    return (
        load_workflow(ROOT / "modules/ouroboros"),
        load_loop(ROOT / "modules/ouroboros"),
        load_aflow(),
        observer(klan),
    )


def dispatch(function, jobs, workers, local_runtime):
    if workers == 1:
        return [function(item, local_runtime) for item in jobs]
    # Spawn on every OS. The parent alone owns the run lock and opens the test set.
    with ProcessPoolExecutor(
        max_workers=min(workers, len(jobs)), mp_context=get_context("spawn")
    ) as pool:
        return list(pool.map(function, jobs))


def transport(folder, protocol, key, stage, extra=()):
    role, seed, series = cells(protocol)[key]
    external = series == TEACHER and stage in ("fit", "aflow")
    return Transport(
        folder / "ledger" / key / stage,
        protocol["routes"][role],
        seed,
        stage,
        pilot=protocol["pilot"],
        protocol=protocol,
        extra=extra,
        proposer=protocol["routes"][TEACHER] if external else None,
    )


def finish(api, identity):
    check_roles(api.protocol, identity, api.stage, api.history)
    return api.finish()


def develop(job, resources=None):
    folder, attempt, protocol, klan, key, train, inner, val = job
    runtime, _, aflow, observe = resources or worker_runtime(klan)
    cfg = protocol["config"]
    role, seed, series = cells(protocol)[key]
    fixture, pilot = protocol["fixture"], protocol["pilot"]
    identity = identities(cfg, role, series)
    print(key, "optimize and validate", flush=True)
    dev = attempt / key / "development"
    dev.mkdir(parents=True)
    fit = transport(folder, protocol, key, "fit")
    with TemporaryDirectory() as scratch:
        engine = SearchEngine(fit, runtime, "ner", Path(scratch) if fixture else dev)
        with redirect_stdout(io.StringIO()) if fixture else nullcontext():
            plan = gepa_search(engine, train, inner, seed, protocol["design"]["steps"])
    receipts = {"fit": finish(fit, identity)}
    graph_api = transport(folder, protocol, key, "aflow")
    programs = optimize_pair(
        graph_api,
        runtime,
        plan,
        train,
        val,
        observe,
        aflow,
        protocol["design"]["aflow_steps"],
        seed,
        dev,
    )
    receipts["aflow"] = finish(graph_api, identity)
    api = transport(folder, protocol, key, "validate")
    records = evaluate(api, runtime, val, plan, observe, "val", dev, hidden=pilot)
    receipts["validate"] = finish(api, identity)
    if fixture:
        choice = {"fixture_only": True}
    else:
        choice = selection(records)
        if pilot:
            choice["hidden_minus_direct"] = contrast(records[DIRECT], records[HIDDEN])
    return {
        "models": identity,
        "plan": plan,
        "aflow": programs,
        "validation": choice,
        "receipts": receipts,
    }


def apply_pair(job, resources=None):
    folder, attempt, protocol, klan, role, seed, frozen, test, transfer = job
    runtime, native, _, observe = resources or worker_runtime(klan)
    extra = [d["id"] for d in transfer] if transfer else []
    shared, results = {}, {}
    for series in SERIES:
        key = cell_key(role, seed, series)
        print(key, "fixed application", flush=True)
        out = attempt / key / "application"
        out.mkdir()
        api = transport(folder, protocol, key, "apply", extra if series == SELF else ())
        plan = frozen[key]["plan"]
        records = evaluate(
            api,
            runtime,
            test,
            plan,
            observe,
            "test",
            out,
            programs=frozen[key]["aflow"],
            native=native,
            shared=shared,
        )
        secondary = None
        if transfer and series == SELF:
            (out / "lab").mkdir()
            secondary = evaluate(
                api, runtime, transfer, plan, observe, "test", out / "lab", lab=True
            )
        receipt = finish(api, frozen[key]["models"])
        results[series] = receipt, records, secondary
    return results


def execute(
    data,
    folder,
    attempt,
    protocol,
    train,
    inner,
    native,
    aflow,
    registry,
    val,
    demo,
    runtime,
    observe,
    klan,
):
    cfg = protocol["config"]
    pilot, fixture = protocol["pilot"], protocol["fixture"]
    ledger, frozen = {}, {}
    schedule = cells(protocol)

    resources = runtime, native, aflow, observe
    jobs = [
        (folder, attempt, protocol, klan, key, train, inner, val) for key in schedule
    ]
    for key, result in zip(
        schedule, dispatch(develop, jobs, protocol["workers"], resources), strict=True
    ):
        frozen[key] = result
        ledger[key] = result["receipts"].copy()

    # No test file is opened until *all* seeds and models have been frozen together.
    lock = {"protocol_sha256": fingerprint(protocol), "programs": frozen}
    locked_json(folder / "frozen.json", lock)
    if read(folder / "protocol.json") != protocol:
        raise RuntimeError("Protocol modified during development")
    for name, expected in protocol["inputs"].items():
        if manifest(data if name == "ruserrc" else data / LAB, name) != expected:
            raise ValueError("Data changed since preflight")
    if read(folder / "frozen.json") != lock:
        raise RuntimeError("Freeze verification failed")
    if registry is not None and not protocol["no_holdout"]:
        register_test(registry, folder, protocol["inputs"]["ruserrc"]["identity"], lock)
    test = demo if demo is not None else split(data, "test", "ner")
    if [d["id"] for d in test] != protocol["application"]:
        raise ValueError("Test identifiers changed")
    disjoint(train, inner, val, test)
    transfer = None
    if not pilot:
        transfer = split(
            data / LAB, "train" if fixture else "test", "ner", 2 if fixture else 0
        )
        if not fixture and {d["source_doc_id"] for d in transfer} != {"text_797561"}:
            raise ValueError("Mixed lab articles")
        disjoint(train, inner, val, test, transfer)

    extra = [d["id"] for d in transfer] if transfer else []
    applications = {series: {} for series in SERIES}
    external, checks = {}, {}
    pairs = [(role, seed) for role in cfg["models"] for seed in protocol["seeds"]]
    jobs = []
    for role, seed in pairs:
        programs = {
            k: frozen[k] for k in (cell_key(role, seed, mode) for mode in SERIES)
        }
        jobs.append(
            (folder, attempt, protocol, klan, role, seed, programs, test, transfer)
        )
    for (role, seed), results in zip(
        pairs, dispatch(apply_pair, jobs, protocol["workers"], resources), strict=True
    ):
        for series, (receipt, records, secondary) in results.items():
            key = cell_key(role, seed, series)
            ledger[key]["apply"] = receipt
            if fixture:
                checks[key] = {k: diagnostics(v) for k, v in records.items()}
                continue
            selected = frozen[key]["validation"]["selected"]
            applications[series][role, seed] = selected, records
            if secondary:
                external[role, seed] = selected, secondary

    if (
        read(folder / "frozen.json") != lock
        or read(folder / "protocol.json") != protocol
    ):
        raise RuntimeError("Modified artifacts during evaluation")
    verify_execution(folder, attempt, protocol, lock, ledger, extra)
    checked = 0
    if fixture:
        result = {"status": "fixture_only", "dispatch": checks}
    else:
        result = {"status": "train_calibration" if pilot else "held_out"}
        for series, records in applications.items():
            target = attempt if series == SELF else attempt / TEACHER
            target.mkdir(exist_ok=True)
            report = summarize(records, cfg, target, pilot=pilot, series=series)
            checked += check_scores(records, test, report)
        compare_mutators(applications, cfg, attempt, pilot=pilot)
        if external:
            report = summarize(external, cfg, attempt, lab=True)
            checked += check_scores(external, transfer, report, lab=True)
    save(attempt / "execution.json", ledger)
    save(
        attempt / "audit.json", {"transfer_ids": extra, "rescored_predictions": checked}
    )
    result.update(
        directory=attempt.name, frozen_sha256=fingerprint(lock), files=seal(attempt)
    )
    save(folder / "complete.json", result)
    print(result["status"], attempt)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path)
    p.add_argument("--klan", type=Path)
    p.add_argument("--settings", type=Path, default=ROOT / "configs/terms.json")
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--workers", type=int, default=int(os.environ.get("LANGUAGEAGENT_WORKERS", "1"))
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--paid", action="store_true")
    mode.add_argument("--local", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    config = read(args.settings)
    if args.check:
        if args.paid or args.resume or args.local:
            p.error("Public preflight only")
        _, design = config_plan(config, False)
        print(design)
        for role, route in check_routes(config).items():
            print(role, route["model"], route["tag"], route["quantization"])
        return
    if args.out is None or not args.klan:
        p.error("Set --out and --klan")
    run(
        args.data,
        args.out,
        args.klan,
        config,
        paid=args.paid,
        local=args.local,
        registry=ROOT / "runs" / "protected",
        pilot=args.pilot,
        workers=args.workers,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
