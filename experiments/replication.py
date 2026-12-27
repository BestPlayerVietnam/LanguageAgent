"""Replicate fixed extraction programs on the remaining training documents, without fitting."""

import argparse
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from threading import BoundedSemaphore

from experiments.roles.program import BASELINE, Program
from experiments.roles.transport import require
from experiments.tagged.codec import render
from experiments.tagged.probe import routes
from experiments.tagged.sequence import SequenceJournal, decode_string
from experiments.tagged.study import SETTINGS, verify, verify_lock
from experiments.tagged.team import Team
from experiments.tagged.wire import checked
from languageagent.corpus import digest, read, split
from languageagent.engine import load_loop
from languageagent.evidence import fingerprint
from languageagent.task import public
from languageagent.term_audit import seal
from languageagent.term_experiment import (
    ROOT,
    disjoint,
    exclusive,
    locked_json,
    observer,
)
from languageagent.terms import SOURCE

SEEDS = (42, 43, 44)
GRAPHS = ("replicas", "specialists", "cascade")
ARMS = (
    "llm",
    "ouroboros",
    "direct",
    *GRAPHS,
    "fixed",
    "ours",
    "vote_replicas",
    "vote_specialists",
)


def majority(answers):
    """Xie et al. §3.3, stage 1. One vote per exact mention per annotator."""
    require(len(answers) == 3, "Expected three annotators")
    counts = Counter()
    for answer in answers:
        previous = 0
        for a, b in answer:
            require(
                type(a) is int and type(b) is int and previous <= a < b, "Invalid vote"
            )
            counts[a, b] += 1
            previous = b
    return sorted(span for span, n in counts.items() if 2 * n > len(answers))


def programs(item):
    frozen = item["programs"]
    return {
        **{a: Program(a, "off", frozen["gepa"]) for a in GRAPHS},
        **{a: Program(**frozen[a]) for a in ("fixed", "ours")},
    }


class BadFormat(Exception):
    """An observed string outside the original grammar. Never re-query it."""


class Reuse(SequenceJournal):
    """One physical response per exact wire input within a document and seed."""

    def request(self, event, body, fake):
        wire = {
            "phase": "application",
            "uid": event["uid"],
            "seed": self.seed,
            "slot": event["slot"],
            "input": fingerprint(body),
        }
        key = fingerprint(wire)
        path = self.root / "events" / self.key / (key + ".json")
        # A document runs sequentially, except for distinct first/second slots.
        # Only different documents (different uid) can reach this point in parallel.
        if key in self.used:
            text = checked(read(path), self.mode, wire, body)
        else:
            for prior in self.markers.get(key, ()):
                require(
                    prior == {"event": wire, "request_sha256": fingerprint(body)},
                    "Changed transport retry",
                )
            with self.slots:
                text, receipt = super().request(wire, body, fake)
            require(key == receipt, "Unexpected receipt key")
        self.seen[event["uid"], event["arm"], event["slot"]] = key
        try:
            decode_string(text, self.lengths[event["uid"]])
        except (TypeError, ValueError) as exc:
            raise BadFormat(key) from exc
        return text, key


def one_model(job):
    folder, p, k, views, hints, readonly = job
    api = Reuse(folder, p, k, load_loop(ROOT / "modules/ouroboros"), readonly=readonly)
    api.lengths = {d["id"]: len(d["tokens"]) for d in views}
    api.seen = {}
    api.slots = BoundedSemaphore(p["workers"])
    api.markers = {}
    for f in folder.glob("timeouts-*/" + k + "-*.json"):
        api.markers.setdefault(f.stem[len(k) + 1 :], []).append(read(f))
    team = Team(api, hints)
    plans = {a: Program(**v) for a, v in p["plans"][k].items()}

    def document(pair):
        i, v = pair
        uid = v["id"]
        rows = {}

        def store(a, events, answer):
            rows[a] = {
                "model": k,
                "uid": uid,
                "arm": a,
                "events": events,
                "prediction": None if answer is None else [list(x) for x in answer],
            }

        arms = ARMS[:-2] if api.seed == 42 else ARMS[2:-2]
        offset = (i + api.seed - 42) % len(arms)
        for arm in arms[offset:] + arms[:offset]:
            try:
                if arm in plans:
                    result = team.run(plans[arm], v, "application", arm)
                    store(
                        arm, [r["event"] for r in result["decisions"]], result["output"]
                    )
                else:
                    prompt = (
                        plans["replicas"].instruction if arm == "direct" else BASELINE
                    )
                    e = {"arm": arm, "uid": uid, "phase": "application", "slot": "only"}
                    r = api.tag(
                        e,
                        render(v, instruction=prompt),
                        api.lengths[uid],
                        raw=arm != "ouroboros",
                    )
                    store(arm, [r["event"]], r["output"])
            except BadFormat:
                ids = [
                    api.seen[uid, arm, s]
                    for s in ("only", "first", "second", "check")
                    if (uid, arm, s) in api.seen
                ]
                require(ids, "Missing format-failure evidence")
                store(arm, ids, None)
        for graph in ("replicas", "specialists"):
            parts = [rows["direct"]["events"][0], *rows[graph]["events"][:2]]
            require(len(set(parts)) == 3, "Missing independent vote")
            raw = [
                read(folder / "events" / k / (key + ".json"))["response"]["raw"]
                for key in parts
            ]
            try:
                answers = [decode_string(t, api.lengths[uid]) for t in raw]
            except (TypeError, ValueError):
                output = None
            else:
                output = majority(answers)
            store("vote_" + graph, parts, output)
        return [rows[a] for a in ARMS if a in rows]

    with ThreadPoolExecutor(max_workers=p["workers"]) as pool:
        futures = [pool.submit(document, pair) for pair in enumerate(views)]
    rows = [r for fut in futures for r in fut.result()]
    require(
        api.used == {f.stem for f in (folder / "events" / k).glob("*.json")}
        and set(api.markers) <= api.used,
        "Unused receipt or attempt",
    )
    print(k, "finished", api.seed, len(api.used), flush=True)
    return rows


def run(parent, folder, cli, mode, seed, *, resume=False, readonly=False):
    cfg = read(SETTINGS)
    base = read(parent / "protocol.json")
    freeze = read(parent / "frozen.json")
    require(
        seed in SEEDS
        and cfg == base["settings"]
        and mode == base["mode"]
        and base["no_holdout"],
        "Wrong protocol",
    )
    verify(parent, cli)
    verify_lock(parent, base, freeze)
    data = split(ROOT / "data", "train", "ner")
    require(len(data) == 79, "Wrong corpus")
    disjoint(data[:56], data[56:])
    views = [public(d, "ner") for d in data[56:]]
    tool = observer(cli)
    hints = {v["id"]: tool(SOURCE, v)["phrases"] for v in views}
    p = {
        "name": "replication-v1",
        "settings": {**cfg, "seed": seed},
        "seed": seed,
        "routes": base["routes"],
        "mode": mode,
        "no_holdout": True,
        "range": [56, 79],
        "inputs": fingerprint(views),
        "hints": fingerprint(hints),
        "workers": 10,
        "programs_from": fingerprint(read(parent / "complete.json")),
        "plans": {
            k: {a: asdict(v) for a, v in programs(freeze["models"][k]).items()}
            for k in cfg["targets"]
        },
        "source": digest(Path(__file__).read_bytes()),
        "arms": list(ARMS if seed == 42 else ARMS[2:]),
        "primary": ["gemma4", "ours", "direct", "exact_micro_f1"],
    }
    if not readonly:
        require(routes(mode, cfg) == p["routes"], "Route drift")

    def launch():
        if readonly:
            require(
                read(folder / "protocol.json") == p
                and read(folder / "complete.json")["events"] == seal(folder / "events"),
                "Evidence changed",
            )
        else:
            locked_json(folder / "protocol.json", p)
        require(
            not list(folder.glob("events/*/pending/*.json")),
            "Resolve unconfirmed transport",
        )
        jobs = [(folder, p, k, views, hints, readonly) for k in cfg["targets"]]
        with ProcessPoolExecutor(
            max_workers=len(jobs), mp_context=get_context("spawn")
        ) as pool:
            rows = [r for group in pool.map(one_model, jobs) for r in group]
        expected = {
            (k, v["id"], a) for k in cfg["targets"] for v in views for a in p["arms"]
        }
        for row in rows:
            expected.remove((row["model"], row["uid"], row["arm"]))
        require(not expected, "Missing row")
        events = seal(folder / "events")
        require(
            set(events)
            == {r["model"] + "/" + key + ".json" for r in rows for key in r["events"]},
            "Missing call",
        )
        if mode == "paid":
            ids = [read(folder / "events" / f)["response"]["id"] for f in events]
            require(len(ids) == len(set(ids)), "Repeated provider receipt")
        stamp = {
            "status": "fixture_only" if mode == "fixture" else "train_predictions",
            "protocol": fingerprint(p),
            "events": events,
            "rows": fingerprint(rows),
            "logical": sum(len(r["events"]) for r in rows),
            "invalid": sum(r["prediction"] is None for r in rows),
        }
        if readonly:
            require(
                read(folder / "predictions.json") == rows
                and read(folder / "complete.json") == stamp,
                "Replay mismatch",
            )
        else:
            locked_json(folder / "predictions.json", rows)
            locked_json(folder / "complete.json", stamp)
        print(
            "Replication",
            seed,
            stamp["status"],
            len(events),
            stamp["logical"],
            stamp["invalid"],
            flush=True,
        )

    if readonly:
        launch()
    else:
        with exclusive(folder, resume):
            launch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    modes = parser.add_mutually_exclusive_group()
    for flag in ("verify", "paid", "local"):
        modes.add_argument("--" + flag, action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.verify and args.resume:
        parser.error("Replay cannot resume")
    mode = (
        read(args.run / "protocol.json")["mode"]
        if args.verify
        else "paid"
        if args.paid
        else "local"
        if args.local
        else "fixture"
    )
    run(
        args.parent,
        args.run,
        Path(os.environ["LANGUAGEAGENT_KLAN"]),
        mode,
        args.seed,
        resume=args.resume,
        readonly=args.verify,
    )
