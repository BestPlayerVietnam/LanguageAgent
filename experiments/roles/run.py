"""Train-only study. No code path opens a holdout or requests a teacher."""

import argparse
import io
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from multiprocessing import get_context
from pathlib import Path
from uuid import uuid4

from languageagent.aflow import load_aflow
from languageagent.corpus import digest, read, save, split
from languageagent.engine import load_loop
from languageagent.evidence import fingerprint
from languageagent.task import public
from languageagent.term_experiment import (
    ROOT,
    disjoint,
    exclusive,
    locked_json,
    manifest,
    provenance,
)
from languageagent.term_transport import check_routes, local_wire

from .actors import SKILL_ROOT, Team, skills
from .program import arms
from .search import assess, optimize
from .transport import Ledger, require

HERE = Path(__file__).resolve().parent
CONF = HERE / "protocol.json"


def partitions(cfg):
    folder = ROOT / "data"
    manifest(folder, "ruserrc")
    train = split(folder, "train", "ner")
    start = cfg["skip_previous"]
    require(type(start) is int and start >= 8, "Overlap with format calibration")
    groups = {}
    for key, label in [
        ("fit", "feedback"),
        ("inner", "inner"),
        ("validation", "validation"),
        ("application", "application"),
    ]:
        n = cfg[label]
        require(
            type(n) is int and n > 0 and start + n <= len(train), "Invalid partition"
        )
        groups[key] = train[start : start + n]
        start += n
    disjoint(train[: cfg["skip_previous"]], *groups.values())
    for group in groups.values():
        for doc in group:
            require(
                all(
                    token.split() == [token] and "@@" not in token and "##" not in token
                    for token in doc["tokens"]
                ),
                "Cannot mark tokens losslessly",
            )
    return groups


def make_protocol(mode, cli, groups, cfg):
    models = read(ROOT / "configs/terms.json")
    require(list(models["models"]) == cfg["models"], "Expected the pinned five targets")
    if mode == "paid":
        require(os.environ.get("ROUTERAI_API_KEY"), "Missing RouterAI key")
        routes = check_routes(models)
        routes.pop("teacher")
    elif mode == "local":
        offered = {m["id"] for m in local_wire("models")["data"]}
        require(
            all(m in offered for m in models["models"].values()), "Missing local models"
        )
        routes = {
            k: {
                "model": m,
                "tag": "local",
                "port": int(os.getenv("LANGUAGEAGENT_LOCAL_PORT", "8000")),
            }
            for k, m in models["models"].items()
        }
    else:
        routes = {
            k: {"model": "fixture/" + k, "tag": "fixture"} for k in models["models"]
        }
    load_loop(ROOT / "modules/ouroboros")
    ident = provenance(cli)
    ident["code"].update(
        {
            p.relative_to(ROOT).as_posix(): digest(p.read_bytes())
            for p in [
                *sorted(HERE.glob("*.py")),
                *sorted(SKILL_ROOT.glob("*/SKILL.md")),
                CONF,
            ]
        }
    )
    return {
        "settings": cfg,
        "mode": mode,
        "no_holdout": True,
        "routes": routes,
        "sources": ident,
        "aflow": load_aflow().provenance(),
        "skills": {k: v["hash"] for k, v in skills().items()},
        "train_digest": digest((ROOT / "data/train.json").read_bytes()),
        "splits": {k: [d["id"] for d in docs] for k, docs in groups.items()},
    }


def task(job):
    root, attempt, p, key, cli, part, locked = job
    name = "search" if locked is None else "application"
    print(key, name, "started", flush=True)
    api = Ledger(root, p, key, p["mode"])
    runner = Team(api, cli)
    require(
        {k: s["hash"] for k, s in runner.skills.items()} == p["skills"],
        "Changed skill package",
    )
    dest = attempt / key / name
    dest.mkdir(parents=True)
    if name == "search":
        with redirect_stdout(io.StringIO()):
            best = optimize(runner, dest, part, p["settings"])
        save(dest / "programs.json", best)
        result = {
            "programs": best,
            "events": {
                k: digest((api.folder / (k + ".json")).read_bytes())
                for k in sorted(api.used)
            },
        }
    else:
        rows = []
        for view in part:
            cache = {}
            for arm, program in arms(locked["programs"]).items():
                if program in cache:
                    origin = cache[program]
                    row = {**origin, "arm": arm, "reused_from": origin["arm"]}
                else:
                    row = {
                        "arm": arm,
                        **runner.execute(program, view, "application", arm),
                    }
                    cache[program] = row
                rows.append(row)
            save(
                dest / (view["id"] + ".json"),
                [x for x in rows if x["id"] == view["id"]],
            )
        result = rows
    print(key, name, "done", len(api.used), flush=True)
    return result


def launch(root, mode, cli, resume=False, workers=5):
    from .audit import finalize

    cfg = read(CONF)
    groups = partitions(cfg)
    protocol = make_protocol(mode, cli, groups, cfg)
    keys = cfg["models"]
    require(type(workers) is int and workers > 0, "Invalid workers")
    protocol["workers"] = workers
    print("Pilot", root, mode, flush=True)
    with exclusive(root, resume):
        locked_json(root / "protocol.json", protocol)
        require(
            not list(root.glob("events/*/pending/*.json")),
            "Check unresolved requests first",
        )
        attempt = root / ("attempt-" + uuid4().hex[:12])
        attempt.mkdir()
        frozen = root / "frozen.json"
        with ProcessPoolExecutor(
            max_workers=min(workers, len(keys)), mp_context=get_context("spawn")
        ) as pool:
            if not frozen.is_file():
                part = [groups[k] for k in ("fit", "inner", "validation")]
                jobs = [(root, attempt, protocol, k, cli, part, None) for k in keys]
                found = dict(zip(keys, pool.map(task, jobs), strict=True))
                require(read(root / "protocol.json") == protocol, "Changed protocol")
                locked_json(
                    frozen,
                    {
                        "protocol": fingerprint(protocol),
                        "attempt": attempt.name,
                        "locked": found,
                    },
                )
            lock = read(frozen)
            require(
                lock["protocol"] == fingerprint(protocol)
                and set(lock["locked"]) == set(keys),
                "Invalid freeze",
            )
            for k, item in lock["locked"].items():
                for event, sha in item["events"].items():
                    require(
                        digest((root / "events" / k / (event + ".json")).read_bytes())
                        == sha,
                        "Changed search evidence",
                    )
            locked_json(root / "application.started", {"frozen": fingerprint(lock)})
            inputs = [public(d, "ner") for d in groups["application"]]
            jobs = [
                (root, attempt, protocol, k, cli, inputs, lock["locked"][k])
                for k in keys
            ]
            records = dict(zip(keys, pool.map(task, jobs), strict=True))
        docs = {d["id"]: d for d in groups["application"]}
        require(
            read(frozen) == lock and read(root / "protocol.json") == protocol,
            "Changed study",
        )
        require(
            make_protocol(mode, cli, partitions(cfg), cfg)
            == {k: v for k, v in protocol.items() if k != "workers"},
            "Environment changed",
        )
        for k, rows in records.items():
            save(
                attempt / k / "predictions.json",
                [assess(docs[r["id"]], r) for r in rows],
            )
        result = finalize(root, attempt, protocol, lock, docs)
        print(result["status"], result["audit"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--paid", action="store_true")
    mode.add_argument("--local", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--workers", type=int, default=int(os.getenv("LANGUAGEAGENT_WORKERS", "5"))
    )
    args = p.parse_args()
    root = args.resume or ROOT / "runs" / ("roles-" + uuid4().hex[:12])
    cli = Path(os.environ["LANGUAGEAGENT_KLAN"])
    launch(
        root,
        "paid" if args.paid else "local" if args.local else "fixture",
        cli,
        bool(args.resume),
        args.workers,
    )


if __name__ == "__main__":
    main()
