"""Paired train-only check of the format and the KLAN information channel."""

import argparse
import csv
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from uuid import uuid4

from experiments.roles.transport import require
from languageagent.corpus import digest, read, save, split
from languageagent.engine import load_loop
from languageagent.evidence import fingerprint
from languageagent.task import public
from languageagent.term_audit import seal
from languageagent.term_experiment import (
    ROOT,
    disjoint,
    exclusive,
    locked_json,
    manifest,
    observer,
    provenance,
)
from languageagent.term_transport import check_routes, local_wire
from languageagent.terms import SOURCE

from .codec import render
from .wire import Journal

HERE = Path(__file__).resolve().parent
CONF = HERE / "calibration.json"
ARMS = ["llm", "ouroboros", "masked", "klan"]


def inputs(cfg, cli):
    require(cfg["split"] == "train" and cfg["arms"] == ARMS, "Train calibration only")
    manifest(ROOT / "data", "ruserrc")
    train = split(ROOT / "data", "train", "ner")
    start, n = cfg["offset"], cfg["documents"]
    require(
        start == 14 and n == 8 and start + n <= len(train), "Unregistered pilot slice"
    )
    docs = train[start : start + n]
    disjoint(train[:start], docs)
    analyze = observer(cli)
    views = [public(doc, "ner") for doc in docs]
    hints = {v["id"]: analyze(SOURCE, v)["phrases"] for v in views}
    return docs, views, hints


def sources(cli):
    info = provenance(cli)
    files = [
        CONF,
        HERE / "__init__.py",
        HERE / "codec.py",
        HERE / "wire.py",
        HERE / "probe.py",
        *sorted((HERE.parent / "roles").glob("*.py")),
        ROOT / "configs/terms.json",
    ]
    info["code"].update(
        {p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in files}
    )
    info["train"] = digest((ROOT / "data/train.json").read_bytes())
    return info


def routes(mode, cfg):
    settings = read(ROOT / "configs/terms.json")
    require(list(settings["models"]) == cfg["targets"], "Changed targets")
    if mode == "paid":
        require(os.environ.get("ROUTERAI_API_KEY"), "Missing RouterAI key")
        all_routes = check_routes(settings)
        return {k: all_routes[k] for k in cfg["targets"]}
    if mode == "local":
        offered = {t["id"] for t in local_wire("models")["data"]}
        require(set(settings["models"].values()) <= offered, "Missing local model")
        return {
            k: {
                "model": m,
                "tag": "local",
                "port": int(os.getenv("LANGUAGEAGENT_LOCAL_PORT", "8000")),
            }
            for k, m in settings["models"].items()
        }
    require(mode == "fixture", "Unknown transport")
    return {k: {"model": "fixture/" + k, "tag": "fixture"} for k in cfg["targets"]}


def run_target(job):
    root, p, key, views, hints, replay = job
    api = Journal(root, p, key, load_loop(ROOT / "modules/ouroboros"), readonly=replay)
    results = []
    for i, v in enumerate(views):
        j = i % len(ARMS)
        for arm in ARMS[j:] + ARMS[:j]:
            event = {"uid": v["id"], "arm": arm, "phase": "application", "slot": "only"}
            msgs = render(
                v,
                hints=hints[v["id"]] if arm in ("klan", "masked") else None,
                masked=arm == "masked",
            )
            answer = api.tag(event, msgs, len(v["tokens"]), raw=arm == "llm")
            results.append({**event, **answer})
        if not replay:
            print(key, "documents", i + 1, "valid", len(results), flush=True)
    require(
        api.used == {f.stem for f in (root / "events" / key).glob("*.json")},
        "Unexpected receipts",
    )
    return results


def summarize(root, p, records, docs):
    truth = {d["id"]: Counter(map(tuple, d["terms"])) for d in docs}
    ids = set()
    summaries = []
    counts = Counter()
    pairs = []
    real = p["mode"] != "fixture"
    for key in p["settings"]["targets"]:
        wanted = {(uid, k) for uid in truth for k in ARMS}
        agg = {arm: Counter() for arm in ARMS}
        usage = {}
        for r in records[key]:
            uid, arm = r["uid"], r["arm"]
            wanted.remove((uid, arm))
            rec = read(root / "events" / key / (r["event"] + ".json"))
            reply = rec["response"]
            pred = Counter(map(tuple, r["output"]))
            hits = (truth[uid] & pred).total()
            counts["valid"] += 1
            if real:
                if p["mode"] == "paid":
                    require(reply["id"] not in ids, "Repeated provider ID")
                    ids.add(reply["id"])
                usage[uid, arm] = reply["tokens"]
                agg[arm].update(reply["tokens"])
                agg[arm].update(
                    tp=hits,
                    fp=pred.total() - hits,
                    fn=truth[uid].total() - hits,
                    documents=1,
                )
        require(not wanted, "Incomplete cells")
        if real:
            for arm, score in agg.items():
                den = 2 * score["tp"] + score["fp"] + score["fn"]
                summaries.append(
                    {
                        "model": key,
                        "arm": arm,
                        **score,
                        "f1": 2 * score["tp"] / den if den else None,
                    }
                )
            for uid in truth:
                a, b = usage[uid, "klan"], usage[uid, "masked"]
                counts["paired"] += 1
                counts["exact_tokens"] += int(a == b)
                pairs.append(
                    {
                        "model": key,
                        "uid": uid,
                        **{field: a[field] - b[field] for field in a},
                    }
                )
    return summaries, pairs, dict(counts)


def verify(root, cli):
    p = read(root / "protocol.json")
    cfg = read(CONF)
    result = read(root / "complete.json")
    require(
        cfg == p["settings"]
        and result["protocol"] == fingerprint(p)
        and p["sources"] == sources(cli)
        and p["no_holdout"],
        "Changed protocol or source",
    )
    require(
        result["events"] == seal(root / "events")
        and result["files"] == seal(root / "results")
        and not list(root.glob("events/*/pending/*.json")),
        "Damaged receipt",
    )
    docs, views, hints = inputs(cfg, cli)
    require(fingerprint([views, hints]) == p["input"], "Different inputs")
    rows = {k: run_target((root, p, k, views, hints, True)) for k in cfg["targets"]}
    scores, pairs, counts = summarize(root, p, rows, docs)
    require(
        counts == result["audit"]
        and result["status"]
        == ("fixture_only" if p["mode"] == "fixture" else "train_calibration"),
        "Invalid summary",
    )
    if p["mode"] != "fixture":
        require(
            read(root / "results/scores.json") == scores
            and read(root / "results/pairs.json") == pairs,
            "Recount disagrees",
        )
    return counts


def launch(root, mode, cli, resume=False):
    cfg = read(CONF)
    docs, views, hints = inputs(cfg, cli)
    p = {
        "settings": cfg,
        "mode": mode,
        "routes": routes(mode, cfg),
        "sources": sources(cli),
        "no_holdout": True,
        "input": fingerprint([views, hints]),
        "ids": [v["id"] for v in views],
    }
    print("Probe", root, mode, flush=True)
    with exclusive(root, resume):
        locked_json(root / "protocol.json", p)
        require(not list(root.glob("events/*/pending/*.json")), "Unresolved transport")
        keys = cfg["targets"]
        with ProcessPoolExecutor(
            max_workers=len(keys), mp_context=get_context("spawn")
        ) as pool:
            tasks = [(root, p, k, views, hints, False) for k in keys]
            rows = dict(zip(keys, pool.map(run_target, tasks), strict=True))
        require(
            read(root / "protocol.json") == p and sources(cli) == p["sources"],
            "Run drift",
        )
        scores, pairs, counts = summarize(root, p, rows, docs)
        dest = root / "results"
        save(dest / "audit.json", counts)
        if mode != "fixture":
            save(dest / "scores.json", scores)
            save(dest / "pairs.json", pairs)
            with (dest / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(scores[0]))
                writer.writeheader()
                writer.writerows(scores)
        save(
            root / "complete.json",
            {
                "status": "fixture_only" if mode == "fixture" else "train_calibration",
                "protocol": fingerprint(p),
                "files": seal(dest),
                "events": seal(root / "events"),
                "audit": counts,
            },
        )
        print("Complete", counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paid", action="store_true")
    mode.add_argument("--local", action="store_true")
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cli = Path(os.environ["LANGUAGEAGENT_KLAN"])
    if args.verify:
        print(verify(args.verify, cli))
    else:
        root = args.resume or ROOT / "runs" / ("tagged-" + uuid4().hex[:12])
        launch(
            root,
            "paid" if args.paid else "local" if args.local else "fixture",
            cli,
            bool(args.resume),
        )
