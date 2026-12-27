"""A separate, deeper train-only study. No path to a holdout."""

import argparse
import io
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from multiprocessing import get_context
from pathlib import Path
from uuid import uuid4

from experiments.roles.actors import SKILL_ROOT
from experiments.roles.transport import require
from languageagent.aflow import load_aflow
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
)
from languageagent.terms import SOURCE

from .deep import SearchJournal, optimize
from .probe import HERE, routes, sources
from .sequence import decode_string
from .team import Team, conditions
from .wire import checked

SETTINGS = HERE / "search.json"


def groups(cfg):
    require(cfg["split"] == "train" and cfg["skip"] >= 22, "Only fresh train data")
    manifest(ROOT / "data", "ruserrc")
    train = split(ROOT / "data", "train", "ner")
    start = cfg["skip"]
    result = {}
    for name in ("fit", "inner", "validation", "application"):
        n = cfg[name]
        require(type(n) is int and n > 0 and start + n <= len(train), "Invalid slice")
        result[name] = train[start : start + n]
        start += n
    disjoint(train[: cfg["skip"]], *result.values())
    return result


def current(cli):
    src = sources(cli)
    src["code"].update(
        {
            p.relative_to(ROOT).as_posix(): digest(p.read_bytes())
            for p in [
                *sorted(HERE.glob("*.py")),
                SETTINGS,
                *sorted(SKILL_ROOT.glob("*/SKILL.md")),
            ]
        }
    )
    src["aflow"] = load_aflow().provenance()
    return src


def stage(job):
    root, attempt, protocol, key, part, locked, cli = job
    applying = locked is not None
    label = "application" if applying else "search"
    print(key, label, "started", flush=True)
    if applying:
        require(
            read(root / "application.started")
            == {"lock": fingerprint(read(root / "frozen.json"))},
            "No global freeze",
        )
        require(all(set(d) == {"id", "tokens"} for d in part), "Label exposure")
        views = part
    else:
        require(not (root / "frozen.json").exists(), "Frozen")
        views = [public(d, "ner") for group in part for d in group]
    tool = observer(cli)
    hints = {v["id"]: tool(SOURCE, v)["phrases"] for v in views}
    target = attempt / key / label
    target.mkdir(parents=True)
    save(target / "hints.json", hints)
    api = SearchJournal(root, protocol, key, load_loop(ROOT / "modules/ouroboros"))
    team = Team(api, hints)
    if not applying:
        with redirect_stdout(io.StringIO()):
            programs = optimize(team, target, part, protocol["settings"])
        save(target / "programs.json", programs)
        result = {
            "programs": programs,
            "files": seal(target),
            "events": {
                uid: digest((root / "events" / key / (uid + ".json")).read_bytes())
                for uid in sorted(api.used)
            },
        }
    else:

        def apply_one(view):
            result = []
            cached = {}
            for arm, policy in conditions(locked["programs"]).items():
                program, masked = policy
                if policy in cached:
                    source = cached[policy]
                    result.append({**source, "arm": arm, "reused_from": source["arm"]})
                else:
                    row = team.run(program, view, "application", arm, masked)
                    cached[policy] = {**row, "arm": arm}
                    result.append(cached[policy])
            return result

        result = [row for group in api.ordered(apply_one, views) for row in group]
        save(target / "output.json", result)
    print(key, label, "finished", len(api.used), flush=True)
    return result


def verify_lock(root, p, lock):
    require(
        lock["protocol"] == fingerprint(p)
        and set(lock["models"]) == set(p["settings"]["targets"]),
        "Incomplete global freeze",
    )
    for k, item in lock["models"].items():
        path = root / lock["attempt"] / k / "search"
        require(
            seal(path) == item["files"]
            and read(path / "programs.json") == item["programs"],
            "Changed search trace",
        )
        for uid, sha in item["events"].items():
            require(
                digest((root / "events" / k / (uid + ".json")).read_bytes()) == sha,
                "Changed search evidence",
            )


def audit(root, p, lock, folder, docs):
    verify_lock(root, p, lock)
    require(
        read(root / "application.started") == {"lock": fingerprint(lock)}
        and not list(root.glob("events/*/pending/*.json")),
        "Unsealed run",
    )
    truth = {d["id"]: Counter(map(tuple, d["terms"])) for d in docs}
    require(list(truth) == p["groups"]["application"], "Document drift")
    counts = Counter()
    results = {}
    ids = set()
    real = p["mode"] != "fixture"
    for k, learned in lock["models"].items():
        data = {}
        edits = Counter()
        dev = Counter()
        for path in (root / "events" / k).glob("*.json"):
            d = read(path)
            e = d["event"]
            require(
                fingerprint(e) == path.stem
                and d["body"]["seed"] == p["settings"]["seed"]
                and d["body"]["model"] == p["routes"][k]["model"],
                "Wrong event",
            )
            checked(d, p["mode"], e, d["body"])
            if p["mode"] == "paid":
                require(d["response"]["id"] not in ids, "Duplicate response")
                ids.add(d["response"]["id"])
            if e["phase"] != "application":
                require(path.stem in learned["events"], "Late development call")
                if e["phase"] == "edit":
                    require(e["uid"] == "edit", "Editor document")
                    edits[e["arm"]] += 1
                else:
                    group = "fit" if e["phase"] == "graph_fit" else e["phase"]
                    require(e["uid"] in p["groups"][group], "Wrong training part")
                dev.update(d["response"].get("tokens", {}))
                counts["search"] += 1
            else:
                data[path.stem] = d
        require(
            edits
            == Counter(
                gepa=p["settings"]["gepa_edits"],
                fixed=p["settings"]["aflow_edits"],
                ours=p["settings"]["aflow_edits"],
            ),
            "Edit count",
        )
        programs = conditions(learned["programs"])
        wanted = {(uid, a) for uid in truth for a in programs}
        agg = {a: Counter() for a in programs}
        usage = {}
        used = set()
        originals = {}
        for row in read(folder / k / "application/output.json"):
            uid, arm = row["id"], row["arm"]
            wanted.remove((uid, arm))
            plan, mask = programs[arm]
            require(
                row["program"] == plan.__dict__ and row["masked"] == mask,
                "Wrong condition",
            )
            ref = row.get("reused_from", arm)
            if ref != arm:
                require(
                    programs[arm] == programs[ref]
                    and row == {**originals[uid, ref], "arm": arm, "reused_from": ref},
                    "Improper reuse",
                )
                counts["reused"] += 1
            else:
                originals[uid, arm] = row
            calls = row["decisions"]
            require(
                len(calls) == 3
                and [c["slot"] for c in calls] == ["first", "second", "check"]
                and len({c["task"] for c in calls}) == 3
                and len({c["parent"] for c in calls}) == 1,
                "Wrong model budget",
            )
            tally = agg[arm]
            per_doc = Counter()
            for c in calls:
                d = data[c["event"]]
                require(
                    d["event"]
                    == {
                        "arm": ref,
                        "phase": "application",
                        "slot": c["slot"],
                        "uid": uid,
                    },
                    "Wrong event linkage",
                )

                tokens = next(doc["tokens"] for doc in docs if doc["id"] == uid)
                require(
                    decode_string(d["response"]["raw"], len(tokens))
                    == list(map(tuple, c["output"])),
                    "Changed prediction",
                )
                used.add(c["event"])
                per_doc.update(d["response"].get("tokens", {}))
                per_doc["calls"] += 1
                per_doc["decisions"] += len(tokens)
            usage[arm, uid] = per_doc
            tally.update(per_doc)
            require(row["output"] == calls[-1]["output"], "Wrong final output")
            pred = Counter(map(tuple, row["output"]))
            hits = (truth[uid] & pred).total()
            tally.update(tp=hits, fp=pred.total() - hits, fn=truth[uid].total() - hits)
            counts["rows"] += 1
        require(not wanted and set(data) == used, "Incomplete matrix")
        counts["application"] += len(used)
        if real:
            scores = {}
            for a, t in agg.items():
                den = 2 * t["tp"] + t["fp"] + t["fn"]
                scores[a] = {
                    **t,
                    "micro_f1": 2 * t["tp"] / den if den else None,
                    "exact_usage_matches_vs_ours": sum(
                        usage[a, u] == usage["ours", u] for u in truth
                    ),
                }
            results[k] = {
                "search": dict(dev),
                "scores": scores,
                "usage": {a: {u: dict(usage[a, u]) for u in truth} for a in programs},
            }
    return dict(counts), results


def launch(root, mode, cli, resume=False):
    cfg = read(SETTINGS)
    parts = groups(cfg)
    workers = int(os.environ.get("LANGUAGEAGENT_DOCUMENT_WORKERS", "1"))
    require(workers > 0, "Expected positive concurrency")
    p = {
        "document_workers": workers,
        "settings": cfg,
        "mode": mode,
        "no_holdout": True,
        "sources": current(cli),
        "routes": routes(mode, cfg),
        "groups": {name: [d["id"] for d in group] for name, group in parts.items()},
    }
    keys = cfg["targets"]
    print("Study", root, mode, flush=True)
    with exclusive(root, resume):
        locked_json(root / "protocol.json", p)
        require(not list(root.glob("events/*/pending/*.json")), "Unconfirmed transport")
        attempt = root / ("attempt-" + uuid4().hex[:12])
        attempt.mkdir()
        freeze = root / "frozen.json"
        with ProcessPoolExecutor(
            max_workers=len(keys), mp_context=get_context("spawn")
        ) as pool:
            if not freeze.exists():
                part = [parts[k] for k in ("fit", "inner", "validation")]
                jobs = [(root, attempt, p, k, part, None, cli) for k in keys]
                found = dict(zip(keys, pool.map(stage, jobs), strict=True))
                require(
                    read(root / "protocol.json") == p and p["sources"] == current(cli),
                    "Development drift",
                )
                locked_json(
                    freeze,
                    {
                        "protocol": fingerprint(p),
                        "attempt": attempt.name,
                        "models": found,
                    },
                )
            lock = read(freeze)
            verify_lock(root, p, lock)
            locked_json(root / "application.started", {"lock": fingerprint(lock)})
            views = [public(d, "ner") for d in parts["application"]]
            jobs = [(root, attempt, p, k, views, lock["models"][k], cli) for k in keys]
            list(pool.map(stage, jobs))
        require(
            read(freeze) == lock
            and read(root / "protocol.json") == p
            and p["sources"] == current(cli),
            "Changed run",
        )
        counts, scores = audit(root, p, lock, attempt, parts["application"])
        if mode != "fixture":
            save(attempt / "scores.json", scores)
        save(
            root / "complete.json",
            {
                "status": "fixture_only" if mode == "fixture" else "train_calibration",
                "protocol": fingerprint(p),
                "lock": fingerprint(lock),
                "attempt": attempt.name,
                "events": seal(root / "events"),
                "files": seal(attempt),
                "audit": counts,
            },
        )
        print("Complete", counts, flush=True)


def verify(root, cli):
    p = read(root / "protocol.json")
    lock = read(root / "frozen.json")
    receipt = read(root / "complete.json")
    folder = root / receipt["attempt"]
    require(
        p["settings"] == read(SETTINGS)
        and p["sources"] == current(cli)
        and p["no_holdout"]
        and receipt["protocol"] == fingerprint(p)
        and receipt["lock"] == fingerprint(lock)
        and receipt["files"] == seal(folder)
        and receipt["events"] == seal(root / "events"),
        "Changed evidence",
    )
    counts, scores = audit(root, p, lock, folder, groups(p["settings"])["application"])
    require(counts == receipt["audit"], "Recount mismatch")
    if p["mode"] != "fixture":
        require(scores == read(folder / "scores.json"), "Different scores")
    return counts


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
        root = args.resume or ROOT / "runs" / ("deep-" + uuid4().hex[:12])
        launch(
            root,
            "paid" if args.paid else "local" if args.local else "fixture",
            cli,
            bool(args.resume),
        )
