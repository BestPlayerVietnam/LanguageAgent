"""Preflight by default. Only explicit 'pilot' can call a model, on train only."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from . import router
from .aflow import AFlowConfig, default_aflow_path, load_aflow
from .budget import GRAPH_ARMS, load_plan
from .corpus import split
from .graph_pilot import pilot
from .workflow import load_workflow


def forecast(
    train, val, application, config, candidates, plan, *, trace_diagnosis=False
):
    """Every proposal evaluated, with verification on all structural children.

    The seed program has no verifier. Choose the most expensive permitted
    graph for the application scenario. Fewer accepted or checked workflows
    reduce the counts. No retries or hidden assumptions about message sizes.
    """
    if any(type(x) is not int or x < 1 for x in (train, val, application)):
        raise ValueError("All three subsets must be nonempty")
    if plan.arms != GRAPH_ARMS or type(candidates) is not int or candidates < 0:
        raise ValueError("Expected paired graph budget and nonnegative count")
    if not config.max_proposals or config.max_rounds != config.max_proposals:
        raise ValueError("Pilot needs one proposal slot per requested round")
    steps = config.max_proposals
    batch = config.validation_repeats * (train + val)
    fixed = (1 + steps) * batch + steps
    if trace_diagnosis:
        fixed += steps
    base = batch + 1 + int(trace_diagnosis)
    arms = {}
    for name, k in zip(GRAPH_ARMS, (0, candidates), strict=True):
        search = fixed + steps * k * batch
        apply = application * (1 + k)
        arms[name] = {
            "search": search,
            "application": apply,
            "fits_search_calls": search <= plan.search.calls,
            "fits_application_calls": apply <= plan.application.calls,
        }
    return {
        "candidates_per_verified_document": candidates,
        "calls": sum(a["search"] + a["application"] for a in arms.values()),
        "arms": arms,
        "can_start_each_arm": base <= plan.search.calls
        and application <= plan.application.calls,
        "fits_call_limits": all(
            a["fits_search_calls"] and a["fits_application_calls"]
            for a in arms.values()
        ),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "mode", choices=("preflight", "pilot"), nargs="?", default="preflight"
    )
    p.add_argument("--task", choices=("ner", "re"), required=True)
    p.add_argument("--budget-plan", type=Path, required=True)
    p.add_argument("--train", type=int, default=1)
    p.add_argument("--val", type=int, default=1)
    p.add_argument("--application", type=int, default=1)
    p.add_argument("--trace-diagnosis", action="store_true")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--selection", choices=("code", "paper"), default="code")
    p.add_argument("--candidates", type=int, nargs="+", default=[0, 1, 3, 15])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-calls", type=int, default=150)
    p.add_argument("--usd", default="0.25")
    p.add_argument("--model")
    p.add_argument("--provider")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument(
        "--ouroboros",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "modules" / "ouroboros",
    )
    p.add_argument("--aflow", type=Path, default=default_aflow_path())
    p.add_argument(
        "--aflow-backend", choices=("upstream", "reference"), default="upstream"
    )
    a = p.parse_args(argv)
    if a.aflow_backend == "upstream" and a.selection != "code":
        p.error("The upstream backend requires --selection code")
    plan = load_plan(a.budget_plan, GRAPH_ARMS, a.max_calls, float(a.usd))
    config = AFlowConfig(
        max_rounds=a.rounds,
        max_proposals=a.rounds,
        validation_repeats=a.repeats,
        selection=a.selection,
        seed=a.seed,
    )
    cases = [
        forecast(
            a.train,
            a.val,
            a.application,
            config,
            k,
            plan,
            trace_diagnosis=a.trace_diagnosis,
        )
        for k in a.candidates
    ]
    size = a.train + a.val + a.application
    ids = [row["id"] for row in split(a.data, "train", a.task, size)]
    if len(set(ids)) != size:
        raise ValueError("Expected disjoint train-only subsets")
    summary = {
        "task": a.task,
        "trace_diagnosis": a.trace_diagnosis,
        "data_source": "train",
        "test_loaded": False,
        "config": asdict(config),
        "aflow_backend": a.aflow_backend,
        "train": ids[: a.train],
        "validation": ids[a.train : a.train + a.val],
        "application": ids[-a.application :],
        "requested_model": a.model,
        "requested_route": a.provider,
        "scope": "calls only, all structural edits add or retain verification, no retries",
        "scenarios": cases,
        "limits": plan.as_dict(),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if a.mode == "preflight":
        return
    if not a.model or not a.provider:
        p.error("Specify an explicit --model and --provider for the paid pilot")
    if not cases[0]["can_start_each_arm"]:
        p.error("Cannot afford the initial programs, a proposal and the application")
    upstream = load_aflow(a.aflow) if a.aflow_backend == "upstream" else None
    router.require_key()
    route = router.check(a.model, a.provider)
    runtime = load_workflow(a.ouroboros)
    folder = a.out / (
        "aflow-pilot-" + a.task + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    folder.mkdir(parents=True, exist_ok=False)
    print("Run:", folder, flush=True)
    api = router.Router(route, folder, a.seed, a.max_calls, float(a.usd), budget=plan)
    pilot(
        api,
        runtime,
        a.data,
        a.task,
        config,
        train=a.train,
        val=a.val,
        application=a.application,
        trace_diagnosis=a.trace_diagnosis,
        upstream=upstream,
    )


if __name__ == "__main__":
    main()
