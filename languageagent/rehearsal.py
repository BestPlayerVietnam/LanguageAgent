"""Offline AFlow/Ouroboros integration check. Uses train only, with scripted proposals."""

import argparse
import json
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from statistics import fmean

from .aflow import (
    AFlowConfig,
    Evaluation,
    Node,
    Proposal,
    Workflow,
    default_aflow_path,
    load_aflow,
    search,
)
from .corpus import digest, read, save, split
from .engine import UPSTREAM
from .fixture import Fixture
from .optimize import base
from .task import document_f1, gold, public, score
from .workflow import WorkflowGraph, graph_for, load_workflow

ALLOWED = ("la_extract", "la_verify_candidate")


def pipeline(task, verify):
    seed = base(task, verified=verify)
    first = Node("extract", ALLOWED[0], seed["instruction"])
    if not verify:
        return Workflow((first,), (), "extract")
    second = Node("verify", ALLOWED[1], seed["verifier"])
    return Workflow((first, second), (("extract", "verify"),), "verify")


def compile_workflow(workflow, inspect_klan=False):
    """Explicit binding for the two registered shapes. Prompts are data only."""
    ordered = workflow.topological_order()
    nodes = {n.id: n for n in workflow.nodes}
    ops = tuple(nodes[key].operator for key in ordered)
    if ops not in (ALLOWED[:1], ALLOWED) or ordered[-1] != workflow.output:
        raise ValueError("Unsupported extraction graph")
    if tuple(workflow.edges) != tuple(pairwise(ordered)):
        raise ValueError("Expected a chain of extraction and optional verification")
    plan = {"instruction": nodes[ordered[0]].prompt, "format": "span"}
    if len(ops) == 2:
        plan["verifier"] = nodes[ordered[1]].prompt
    return graph_for(len(ops) == 2, inspect_klan), plan


def execute(runtime, task, workflow, doc, send, klan_cli=None):
    graph, plan = compile_workflow(workflow, klan_cli is not None)
    row = runtime.predict(graph, task, plan, public(doc, task), send, klan_cli=klan_cli)
    for name, key in (("score", "output"), ("before", "initial")):
        row[name] = score(gold(doc, task), [tuple(v) for v in row[key]], row["invalid"])
    if (
        row["score"]["tp"] > row["before"]["tp"]
        or row["score"]["fp"] > row["before"]["fp"]
    ):
        raise ValueError("A filter cannot add predictions")
    return row


def compare_search(
    runtime, task, train, val, propose, transport, config, *, fixed_graph, upstream=None
):
    """Apply both experimental conditions with one executor and one search algorithm.

    The proposal function can see train trajectories and an aggregate validation
    score, never validation texts, labels or individual predictions. The caller
    supplies a separate transport for each document and phase.
    """
    ids = [d["id"] for d in [*train, *val]]
    if not train or not val or len(set(ids)) != len(ids):
        raise ValueError("Need disjoint, unique training and validation documents")

    def evaluate(workflow, repeat):
        def apply(doc, phase):
            return execute(
                runtime, task, workflow, doc, transport(phase, doc["id"], repeat)
            )

        train_rows = []
        for d in train:
            row = apply(d, "train")
            train_rows.append(
                {
                    "public": public(d, task),
                    "expected": gold(d, task),
                    "trajectory": row,
                }
            )
        val_rows = [apply(d, "val") for d in val]
        metric = fmean(document_f1(row) for row in val_rows)
        return Evaluation(metric, tuple(train_rows))

    return search(
        pipeline(task, False),
        propose,
        evaluate,
        allowed_operators=ALLOWED,
        config=config,
        fixed_graph=fixed_graph,
        upstream=upstream,
    )


def scripted_proposal(task, context):
    """A fixture exercises a graph edit and its prompt-only control. No quality claim."""
    initial = pipeline(task, False)
    extract = initial.nodes[0]
    changed = Node(extract.id, extract.operator, extract.prompt + " [offline fixture]")
    if context.fixed_graph:
        return Proposal(
            Workflow((changed,), (), initial.output), "fixture: change extraction text"
        )
    return Proposal(pipeline(task, True), "fixture: add binary verification")


def rehearse(
    data, output, repo, task, *, seed=42, selection="code", klan_cli=None, upstream=None
):
    # Reserve one further train document to check serialization and replay.
    training, validation, replay = split(data, "train", task, 3)
    runtime = load_workflow(repo)
    config = AFlowConfig(
        max_rounds=1,
        max_proposals=1,
        validation_repeats=1,
        seed=seed,
        selection=selection,
    )
    folder = output / (
        "rehearsal-" + task + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    folder.mkdir(parents=True, exist_ok=False)
    stub = Fixture()
    stub.task = task
    manifest = read(data / "manifest.json")
    protocol = {
        "status": "fixture_only",
        "data_source": "train",
        "task": task,
        "source_sha256": manifest["splits"]["train"]["sha256"],
        "ids": [training["id"], validation["id"], replay["id"]],
        "ouroboros": UPSTREAM,
        "selection": selection,
        "aflow": upstream.provenance()
        if upstream is not None
        else {"backend": "reference"},
        "validation_objective": "mean_document_f1_empty_agreement_1",
        "seed": seed,
        "generator": "scripted_proposal",
        "code": {
            f.name: digest(f.read_bytes()) for f in Path(__file__).parent.glob("*.py")
        },
    }
    save(folder / "protocol.json", protocol)
    records = {}
    for arm, fixed in (("fixed", True), ("structural", False)):

        def transport(phase, uid, repeat, arm=arm):
            def send(messages, kind):
                return stub.call(messages, arm, phase, uid, kind)

            return send

        result = compare_search(
            runtime,
            task,
            [training],
            [validation],
            lambda ctx: scripted_proposal(task, ctx),
            transport,
            config,
            fixed_graph=fixed,
            upstream=upstream,
        )
        if len(result.rounds) != 2:
            raise RuntimeError("The scripted proposal was not evaluated")
        journal = result.to_dict()
        journal["status"] = "fixture_only"
        save(folder / f"{arm}-history.json", journal)
        saved = read(folder / f"{arm}-history.json")
        chosen = Workflow.from_dict(saved["best_workflow"])
        if chosen != result.best.workflow:
            raise ValueError("Winner changed during serialization")
        graph, plan = compile_workflow(chosen)
        save(
            folder / f"{arm}-frozen.json",
            {
                "status": "fixture_only",
                "round": result.best.id,
                "workflow": chosen.to_dict(),
                "native": graph.as_dict(),
                "plan": plan,
            },
        )
        receipts = []
        # Replay every candidate, even when the baseline wins a tie.
        for entry, original in zip(saved["rounds"], result.rounds, strict=True):
            restored = Workflow.from_dict(entry["workflow"])
            if restored != original.workflow:
                raise ValueError("Graph round-trip failed")
            graph, plan = compile_workflow(restored, klan_cli is not None)
            encoded = json.loads(json.dumps({"graph": graph.as_dict(), "plan": plan}))
            first = execute(
                runtime,
                task,
                original.workflow,
                replay,
                transport("replay", replay["id"], 0),
                klan_cli,
            )
            again = runtime.predict(
                WorkflowGraph.from_dict(encoded["graph"]),
                task,
                encoded["plan"],
                public(replay, task),
                transport("replay", replay["id"], 1),
                klan_cli=klan_cli,
            )
            if any(
                first[k] != again[k]
                for k in (
                    "output",
                    "initial",
                    "invalid",
                    "checks",
                    "operations",
                    "native_tool_calls",
                )
            ):
                raise ValueError("Replayed receipt differs")
            receipts.append(
                {
                    "round": entry["id"],
                    "selected": entry["id"] == result.best.id,
                    "workflow": encoded,
                    "native_tool_calls": again["native_tool_calls"],
                    "operations": again["operations"],
                    "replay_equal": True,
                }
            )
        save(
            folder / f"{arm}-replay.json",
            {"status": "fixture_only", "replays": receipts},
        )
        records[arm] = {
            "rounds": len(result.rounds),
            "topologies": len({r.workflow.topology() for r in result.rounds}),
            "replayed": len(receipts),
            "tools": [
                [item["tool"] for item in r["native_tool_calls"]] for r in receipts
            ],
        }
    if records["fixed"]["topologies"] != 1 or records["structural"]["topologies"] != 2:
        raise RuntimeError("Rehearsal did not exercise both conditions")
    save(
        folder / "summary.json",
        {
            "status": "fixture_only",
            "conditions": records,
            "simulated_responses": stub.calls,
            "api_calls": 0,
            "usd": 0,
            "test_loaded": False,
        },
    )
    return folder


def main():

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument(
        "--ouroboros",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "modules" / "ouroboros",
    )
    ap.add_argument("--task", choices=["ner", "re"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selection", choices=["code", "paper"], default="code")
    ap.add_argument(
        "--inspect-klan",
        type=Path,
        help="Run a trusted KLAN CLI for replay diagnostics only.",
    )
    ap.add_argument("--aflow", type=Path, default=default_aflow_path())
    ap.add_argument(
        "--aflow-backend", choices=("upstream", "reference"), default="upstream"
    )
    args = ap.parse_args()
    if args.aflow_backend == "upstream" and args.selection != "code":
        ap.error("The upstream backend requires --selection code")
    upstream = load_aflow(args.aflow) if args.aflow_backend == "upstream" else None
    folder = rehearse(
        args.data,
        args.out,
        args.ouroboros,
        args.task,
        seed=args.seed,
        selection=args.selection,
        klan_cli=args.inspect_klan,
        upstream=upstream,
    )
    print(folder)
    print(json.dumps(read(folder / "summary.json"), indent=2))


if __name__ == "__main__":
    main()
