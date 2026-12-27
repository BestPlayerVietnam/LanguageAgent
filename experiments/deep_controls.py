"""One-turn references for a completed train-only three-turn study."""

import argparse
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from experiments.roles.transport import require
from experiments.tagged.codec import render
from experiments.tagged.probe import routes
from experiments.tagged.sequence import SequenceJournal, decode_string
from experiments.tagged.study import SETTINGS, groups, verify
from languageagent.corpus import digest, read, save
from languageagent.engine import load_loop
from languageagent.evidence import fingerprint
from languageagent.task import public
from languageagent.term_audit import seal
from languageagent.term_experiment import ROOT, exclusive, locked_json

ARMS = ("llm", "ouroboros")


def record(job):
    folder, p, key, views, readonly = job
    api = SequenceJournal(
        folder, p, key, load_loop(ROOT / "modules/ouroboros"), readonly=readonly
    )

    def run(pair):
        i, view = pair
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            e = {"arm": arm, "phase": "application", "uid": view["id"], "slot": "only"}
            api.tag(e, render(view), len(view["tokens"]), raw=arm == "llm")

    with ThreadPoolExecutor(max_workers=p["workers"]) as pool:
        list(pool.map(run, enumerate(views)))
    require(
        api.used == {f.stem for f in (folder / "events" / key).glob("*.json")},
        "Unaccounted query",
    )
    return len(api.used)


def score_controls(folder, p, docs):
    expected = {
        (key, arm, d["id"])
        for d in docs
        for key in p["settings"]["targets"]
        for arm in ARMS
    }
    lookup = {d["id"]: d for d in docs}
    ids = set()
    counts = {}
    examples = []
    for f in sorted((folder / "events").glob("*/*.json")):
        rec = read(f)
        e = rec["event"]
        k, a, u = f.parent.name, e["arm"], e["uid"]
        expected.remove((k, a, u))
        d = lookup[u]
        out = Counter(decode_string(rec["response"]["raw"], len(d["tokens"])))
        gold = Counter(map(tuple, d["terms"]))
        hits = (gold & out).total()
        response = rec["response"]
        if p["mode"] == "paid":
            require(response["id"] not in ids, "Duplicate provider ID")
            ids.add(response["id"])
        nums = {
            "tp": hits,
            "fp": out.total() - hits,
            "fn": gold.total() - hits,
            "decisions": len(d["tokens"]),
            "calls": 1,
            **response.get("tokens", {}),
        }
        counts.setdefault(k, {}).setdefault(a, Counter()).update(nums)
        examples.append({"model": k, "arm": a, "id": u, **nums})
    require(not expected, "Missing controls")
    for summaries in counts.values():
        for v in summaries.values():
            den = 2 * v["tp"] + v["fp"] + v["fn"]
            v["micro_f1"] = 2 * v["tp"] / den if den else None
    return {"scores": counts, "documents": examples}


def controls(parent, cli, mode, *, resume=False, readonly=False):
    cfg = read(SETTINGS)
    parent_p = read(parent / "protocol.json")
    require(
        parent_p["mode"] == mode
        and parent_p["settings"] == cfg
        and parent_p["no_holdout"],
        "This reference must match the train-only parent",
    )
    verify(parent, cli)
    docs = groups(cfg)["application"]
    views = [public(d, "ner") for d in docs]
    require(
        [d["id"] for d in views] == parent_p["groups"]["application"], "Changed inputs"
    )
    if not readonly:
        require(routes(mode, cfg) == parent_p["routes"], "Different routes")
    p = {
        "name": "single-turn-controls",
        "settings": cfg,
        "mode": mode,
        "routes": parent_p["routes"],
        "parent": fingerprint(read(parent / "complete.json")),
        "source": digest(Path(__file__).read_bytes()),
        "arms": list(ARMS),
        "input": fingerprint(views),
        "workers": 4,
    }
    folder = parent / "one-turn"

    def launch():
        if readonly:
            old = read(folder / "complete.json")
            require(
                read(folder / "protocol.json") == p
                and old["events"] == seal(folder / "events")
                and old["protocol"] == fingerprint(p),
                "Damaged controls",
            )
        else:
            locked_json(folder / "protocol.json", p)
        require(
            not list(folder.glob("events/*/pending/*.json")), "Unconfirmed transport"
        )
        with ProcessPoolExecutor(
            max_workers=len(cfg["targets"]), mp_context=get_context("spawn")
        ) as pool:
            total = sum(
                pool.map(
                    record, [(folder, p, k, views, readonly) for k in cfg["targets"]]
                )
            )
        require(
            total == len(cfg["targets"]) * len(ARMS) * len(views), "Incomplete matrix"
        )
        if mode != "fixture":
            table = score_controls(folder, p, docs)
            if readonly:
                require(table == read(folder / "scores.json"), "Different counts")
            else:
                save(folder / "scores.json", table)
        status = "fixture_only" if mode == "fixture" else "train_calibration"
        if not readonly:
            save(
                folder / "complete.json",
                {
                    "status": status,
                    "events": seal(folder / "events"),
                    "protocol": fingerprint(p),
                    "total": total,
                },
            )
        else:
            require(
                old["status"] == status and old["total"] == total, "Incorrect receipt"
            )
        print("Controls", status, total, flush=True)

    if readonly:
        launch()
    else:
        with exclusive(folder, resume):
            launch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paid", action="store_true")
    mode.add_argument("--local", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    key = (
        read(args.parent / "protocol.json")["mode"]
        if args.verify
        else ("paid" if args.paid else "local" if args.local else "fixture")
    )
    controls(
        args.parent,
        Path(os.environ["LANGUAGEAGENT_KLAN"]),
        key,
        resume=args.resume,
        readonly=args.verify,
    )
