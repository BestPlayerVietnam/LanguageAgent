import argparse
import json
import os
import random
import sys
import urllib.request
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from . import corpus, router
from .budget import BudgetExceeded, load_plan, pilot_feasibility
from .corpus import read, save, split
from .engine import UPSTREAM, Engine, load_loop
from .fixture import Fixture
from .klan import benchmark
from .optimize import (
    ARMS,
    CONTROLS,
    SEARCH_ARMS,
    VERIFIED_ARMS,
    base,
    gepa_search,
    one_edit,
)
from .report import paired_effects, summary, write_table

CACHE = Path(os.getenv("LOCALAPPDATA", Path.home() / ".cache")) / "LanguageAgent"
KLAN = Path(
    os.getenv(
        "LANGUAGEAGENT_KLAN",
        Path(os.getenv("KLAN_HOME", CACHE / "station" / "klan"))
        / "Release/klan_cli.exe",
    )
)


def arms_for(args):
    return (
        list(ARMS)
        + (["one_edit"] if args.one_edit else [])
        + (list(CONTROLS) if args.control else [])
    )


def prepare_splits(args):
    """Keep a paid calibration entirely within train, with disjoint subsets."""
    if min(args.train, args.val, args.test) < 0:
        raise ValueError("Document counts cannot be negative")
    if args.pilot:
        if min(args.train, args.val, args.test) < 1:
            raise ValueError("Pilot requires explicit positive train/val/test sizes")
        middle = args.train + args.val
        docs = split(args.data, "train", args.task, middle + args.test)
        return docs[: args.train], docs[args.train : middle], docs[middle:]
    if args.mode == "smoke":
        subset = split(args.data, "train", args.task, 4)
        return subset[:2], split(args.data, "val", args.task, 2), subset[2:]
    return (
        split(args.data, "train", args.task, args.train),
        split(args.data, "val", args.task, args.val),
        None,
    )


def run(args):
    fixture = args.mode == "smoke"
    if not (1 <= args.steps <= 50 and args.usd > 0 and args.max_calls > 0):
        raise ValueError("Invalid budget")
    if fixture:
        args.train, args.val, args.test, args.steps = 2, 2, 2, 2
    arms = arms_for(args)
    plan = (
        load_plan(args.budget_plan, arms, args.max_calls, args.usd)
        if args.budget_plan
        else None
    )
    train, val, reserved = prepare_splits(args)
    manifest = read(args.data / "manifest.json")
    available = manifest["splits"]["test"]["re_docs" if args.task == "re" else "docs"]
    if reserved is None and not (0 <= args.test <= available):
        raise ValueError("Invalid test size")
    n = len(reserved) if reserved is not None else args.test or available
    forecast = pilot_feasibility(
        arms,
        len(train),
        len(val),
        n,
        args.steps,
        plan,
        candidates_per_document=getattr(args, "candidates", (0, 1, 3, 5)),
        max_calls=args.max_calls,
        usd=args.usd,
    )
    if args.mode == "preflight":
        print(
            json.dumps(
                {
                    "task": args.task,
                    "pilot": args.pilot,
                    "test_loaded": False,
                    "requested_route": {"model": args.model, "tag": args.provider},
                    "route_checked": False,
                    "train": [d["id"] for d in train],
                    "validation": [d["id"] for d in val],
                    "application_from_train": [d["id"] for d in reserved]
                    if reserved
                    else None,
                    "forecast": forecast,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if not fixture:
        if not forecast["lower_bound"]["fits_call_limits"]:
            raise ValueError(
                "Call limits below mandatory work. Run preflight before changing scope."
            )
        if not forecast["scenarios"][0]["fits_call_limits"]:
            print(
                "Warning: even with zero checks, scoring each change can exceed call limits.",
                file=sys.stderr,
            )
        router.require_key()
    route = (
        {"model": "fixture", "provider": "offline"}
        if fixture
        else router.check(args.model, args.provider)
    )
    loop = load_loop(args.ouroboros)
    mode = "pilot" if args.pilot and not fixture else args.mode
    folder = args.out / (
        mode + "-" + args.task + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    folder.mkdir(parents=True, exist_ok=False)
    print("Run:", folder, flush=True)
    api = (
        Fixture()
        if fixture
        else router.Router(
            route, folder, args.seed, args.max_calls, args.usd, budget=plan
        )
    )
    if fixture:
        api.task = args.task
    random.Random(args.seed).shuffle(train)
    config = {
        "provider": route,
        "protocol": "gepa-component-verification-v3",
        "gepa": version("gepa"),
        "ouroboros": UPSTREAM,
        "seed": args.seed,
        "task": args.task,
        "arms": arms,
        "fixture": fixture,
        "steps": args.steps,
        "train": [x["id"] for x in train],
        "validation": [x["id"] for x in val],
        "test_size": n,
        "application_source": "train" if reserved is not None else "test",
        "application_from_train": [d["id"] for d in reserved] if reserved else None,
        "budget_plan": plan.as_dict() if plan else None,
        "pilot": args.pilot,
        "budgets_enforced": plan is not None and not fixture,
        "manifest": manifest,
        "max_calls": args.max_calls,
        "usd": args.usd,
        "python": sys.version,
        "code": {
            f.name: corpus.digest(f.read_bytes())
            for f in Path(__file__).parent.glob("*")
            if f.suffix in (".py", ".ps1")
        },
    }
    save(folder / "protocol.json", config)
    try:
        save(folder / "forecast.json", forecast)
        engine = Engine(api, loop, args.task, folder)
        plans = {k: base(args.task, verified=k in VERIFIED_ARMS) for k in arms}
        for name in SEARCH_ARMS:
            if name in arms:
                print("GEPA search:", name, flush=True)
                plans[name] = gepa_search(
                    engine, train, val, args.seed, args.steps, name
                )
        if args.one_edit:
            plans["one_edit"] = one_edit(engine, train)
        save(folder / "frozen.json", plans)
        if not fixture:
            api.freeze_search()
        search = api.calls
        print("Frozen plans. Evaluation", flush=True)
        test = (
            reserved if reserved is not None else split(args.data, "test", args.task, n)
        )
        rows = {k: [] for k in arms}
        for i, d in enumerate(test):
            # Rotate method order to spread transient provider effects.
            j = i % len(arms)
            for arm in arms[j:] + arms[:j]:
                rows[arm].extend(engine.evaluate(arm, "test", plans[arm], [d]))
        res = {
            "status": "fixture_only"
            if fixture
            else ("pilot_only" if args.pilot else "complete"),
            "budget": None if fixture else api.budget_snapshot(),
            "calls": api.calls,
            "search_calls": search,
            "usd": api.cost,
            "ids": [d["id"] for d in test],
        }
        if not fixture:
            events = [
                json.loads(line)
                for line in (folder / "usage.jsonl")
                .read_text(encoding="utf8")
                .splitlines()
            ]
            res.update(
                task=args.task,
                model=route["model"],
                tag=route["tag"],
                seed=args.seed,
                scores=summary(rows, events),
            )
            res["comparisons"] = paired_effects(rows, res["scores"])
            write_table(folder, res)
        save(folder / "summary.json", res)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    except BaseException as exc:
        save(
            folder / "incomplete.json",
            {
                "error": type(exc).__name__,
                "calls": api.calls,
                "usd": api.cost,
                "budget": None if fixture else api.budget_snapshot(),
                "violation": exc.as_dict() if isinstance(exc, BudgetExceeded) else None,
            },
        )
        raise


def main():
    ap = argparse.ArgumentParser(
        description="RuSERRC v2. Only run makes paid model calls."
    )
    ap.add_argument(
        "mode", choices=["prepare", "check", "klan", "smoke", "run", "preflight"]
    )
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--archive", type=Path)
    ap.add_argument(
        "--pilot",
        action="store_true",
        help="Use three disjoint train subsets. Never touches the test split.",
    )
    ap.add_argument(
        "--budget-plan",
        type=Path,
        help="JSON ceilings per method and stage for real runs or preflight",
    )
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument(
        "--ouroboros",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "modules" / "ouroboros",
    )
    ap.add_argument("--klan", type=Path, default=KLAN)
    ap.add_argument("--task", choices=["ner", "re"], default="ner")
    ap.add_argument("--train", type=int, default=4)
    ap.add_argument("--val", type=int, default=4)
    ap.add_argument("--test", type=int, default=8)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument(
        "--candidates",
        type=int,
        nargs="+",
        default=[0, 1, 3, 5],
        help="Accounting scenarios only, never truncates predictions",
    )
    ap.add_argument("--one-edit", action="store_true")
    ap.add_argument(
        "--control",
        action="store_true",
        help="Add fixed and extractor-only two-stage controls and GEPA inside one-stage Ouroboros",
    )
    ap.add_argument("--model", default=router.MODEL)
    ap.add_argument("--provider", default=router.TAG)
    ap.add_argument("--max-calls", type=int, default=150)
    ap.add_argument("--usd", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.mode == "prepare":
        archive = args.archive
        if not archive:
            args.data.mkdir(exist_ok=True, parents=True)
            archive = args.data / "ruserrc_v2.zip"
            if not archive.exists():
                raw = urllib.request.urlopen(corpus.SOURCE, timeout=40).read()
                if corpus.digest(raw) != corpus.SHA:
                    raise ValueError("Unexpected archive")
                archive.write_bytes(raw)
        result = corpus.prepare(archive, args.data)
        print(
            {
                k: (v["docs"], v["terms"], v["relations"])
                for k, v in result["splits"].items()
            }
        )
    elif args.mode == "check":
        print(router.check(args.model, args.provider))
        if os.getenv("OPENROUTER_API_KEY"):
            key = router.get("key")
            print(
                {
                    k: key.get(k)
                    for k in ("limit_remaining", "free_model_daily_requests")
                }
            )
        else:
            print("Public catalog OK. No API key in this session.")
    elif args.mode == "klan":
        result = benchmark(args.klan, split(args.data, "train", "ner"))
        result.update(
            corpus_sha256=corpus.SHA,
            split="train",
        )
        save(args.out / "klan-ruserrc-train.json", result)
        print(result["results"])
    else:
        run(args)


if __name__ == "__main__":
    main()
