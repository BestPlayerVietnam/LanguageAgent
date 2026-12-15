"""Paired observation ablations on development documents, never on the test split."""

import argparse
import os
from collections import Counter
from pathlib import Path
from statistics import fmean

from modules.autosaddler.pareto import pareto_front

from . import router
from .aflow import Workflow
from .budget import GRAPH_ARMS, TOOL_ARMS, load_plan, money
from .corpus import digest, read, save, split
from .engine import UPSTREAM, log
from .evidence import SOURCES, Examples, Toolbox, fingerprint
from .fixture import Fixture
from .klan import morphology_sources
from .optimize import base
from .rehearsal import compile_workflow
from .task import document_f1, gold, micro, public, score
from .workflow import WorkflowGraph, load_workflow

DIRECT, HIDDEN, VISIBLE, ROUTED = TOOL_ARMS
TARGETS = {
    "inscriptor": "Выдели все упоминания понятий вычислительной лингвистики следующих классов без указания класса в ответе: Person, Dataset, Environment, Library, Organization, Value, Lang, Date, Model, Activity, Task, InfoResource, Method, Metric, Object, Application, Science.",
    "factrueval": "Выдели упоминания персон, организаций, мест, территориальных организаций, проектов и объектов инфраструктуры. Для разрывного упоминания укажи интервал от первого до последнего токена. Верни границы без класса.",
}


def program(manifest, task, docs, fixture, route, folder=None, arm=None):
    """Bind a fixed extraction plan, an existing GEPA plan or a compiled AFlow graph."""
    dataset = manifest.get("dataset", "ruserrc")
    if dataset not in ("ruserrc", *TARGETS) or (task != "ner" and dataset != "ruserrc"):
        raise ValueError("Unsupported task or corpus")
    if folder is None and arm is None:
        plan = base(task)
        if dataset in TARGETS:
            plan["instruction"] = TARGETS[dataset]
        return plan
    if folder is None or arm is None or dataset != "ruserrc":
        raise ValueError("Specify a compatible RuSERRC run and arm together")
    protocol = read(folder / "protocol.json")
    result = read(folder / "summary.json")
    graph = arm in GRAPH_ARMS
    if not graph and arm not in ("ours", "gepa", "extract_only", "ouro_gepa"):
        raise ValueError("Unknown frozen program")
    saved = protocol["route"] if graph else protocol["provider"]
    train = (
        protocol["source_sha256"]
        if graph
        else protocol["manifest"]["splits"]["train"]["sha256"]
    )
    if (
        protocol["task"] != task
        or protocol["fixture"] != fixture
        or protocol["protocol"]
        != ("aflow-train-pilot-v1" if graph else "gepa-component-verification-v3")
        or not (graph or protocol["pilot"])
        or result["status"] != ("fixture_only" if fixture else "pilot_only")
        or train != manifest["splits"]["train"]["sha256"]
        or (not fixture and saved != route)
    ):
        raise ValueError("Incompatible training run")
    applied = protocol.get("application" if graph else "application_from_train") or []
    if set(protocol["train"] + protocol["validation"] + applied) & {
        d["id"] for d in docs
    }:
        raise ValueError("Program fitted on pilot documents or already applied to them")
    frozen = read(folder / "frozen.json")[arm]
    return compile_workflow(Workflow.from_dict(frozen))[1] if graph else frozen


def configurations(plan, source, menu, method="single"):
    if source not in menu:
        raise ValueError("The fixed observation must be available to the router")
    verify = "verifier" in plan
    return {
        DIRECT: WorkflowGraph(verify, method=method),
        HIDDEN: WorkflowGraph(verify, method=method, sources=(source,), visible=False),
        VISIBLE: WorkflowGraph(verify, method=method, sources=(source,)),
        ROUTED: WorkflowGraph(verify, method=method, sources=tuple(menu), routed=True),
    }


def output(row):
    return Counter(map(tuple, row["output"]))


def contrast(left, right):
    """Decompose a paired change even for cancelling gains and losses, with multiplicity."""
    pairs = list(zip(left, right, strict=True))
    if not pairs or any(a["id"] != b["id"] for a, b in pairs):
        raise ValueError("Unpaired documents")
    counts = Counter(changed_docs=0, added_tp=0, removed_tp=0, added_fp=0, removed_fp=0)
    for a, b in pairs:
        if a["reference"] != b["reference"]:
            raise ValueError("Unpaired reference")
        ref = Counter(map(tuple, a["reference"]))
        old, new = output(a), output(b)
        counts["changed_docs"] += int(old != new or a["invalid"] != b["invalid"])
        for key, x, y in [("added", new, old), ("removed", old, new)]:
            counts[key + "_tp"] += ((x & ref) - (y & ref)).total()
            counts[key + "_fp"] += ((x - ref) - (y - ref)).total()
        counts["added_fp"] += max(0, b["invalid"] - a["invalid"])
        counts["removed_fp"] += max(0, a["invalid"] - b["invalid"])
    x, y = micro(left)["f1"], micro(right)["f1"]
    return {**counts, "delta_micro_f1": None if x is None or y is None else y - x}


def portfolio(rows, charges, limit):
    """Non-dominance on common validation inputs. Keep every maximizer on ties."""
    if not rows or set(charges) != set(rows):
        raise ValueError("Incomplete portfolio")
    ids = [r["id"] for r in next(iter(rows.values()))]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or any([r["id"] for r in group] != ids for group in rows.values())
    ):
        raise ValueError("Compare identical validation sets only")
    costs = {k: money(c) for k, c in charges.items()}
    objectives = {k: fmean(map(document_f1, group)) for k, group in rows.items()}

    frontier = pareto_front({k: (objectives[k], costs[k]) for k in rows})
    cap = money(limit)
    eligible = [k for k in frontier if costs[k] <= cap]
    return {
        "mean_document_f1": objectives,
        "usd": {k: str(v) for k, v in costs.items()},
        "frontier": frontier,
        "cap_usd": str(cap),
        "selected": [
            k for k in eligible if objectives[k] == max(objectives[j] for j in eligible)
        ],
    }


def receipts(row):
    calls = Counter(
        r["tool"][3:] for r in row["native_tool_calls"] if r["tool"][3:] in SOURCES
    )
    results = {
        r["tool"][3:]: r["result"]
        for r in row["operations"]
        if r["tool"][3:] in SOURCES
    }
    if any(r["is_error"] for r in row["native_tool_calls"]) or calls != Counter(
        list(results)
    ):
        raise ValueError("Missing native dispatch")
    hashes = {key: fingerprint(value["observation"]) for key, value in results.items()}
    if any(v["sha256"] != hashes[k] for k, v in results.items()) or row.get(
        "delivered", {}
    ) != {k: hashes[k] for k, v in results.items() if v["visible"]}:
        raise ValueError("Observation delivery mismatch")
    return hashes


def evaluate(api, runtime, docs, task, plan, graphs, box, phase, folder):
    records = {arm: [] for arm in TOOL_ARMS}
    for index, doc in enumerate(docs):
        uid = doc["id"]
        # Rotate the execution order to spread transient service effects.
        i = index % len(TOOL_ARMS)
        for arm in TOOL_ARMS[i:] + TOOL_ARMS[:i]:

            def send(messages, kind, arm=arm, uid=uid):
                return api.call(messages, arm, phase, uid, kind)

            row = runtime.predict(
                graphs[arm],
                task,
                plan,
                public(doc, task),
                send,
                observe=box if arm != DIRECT else None,
            )
            row["receipts"] = receipts(row)
            if not api.fixture:
                row["reference"] = gold(doc, task)
                row["score"] = score(
                    row["reference"], list(output(row).elements()), row["invalid"]
                )
            records[arm].append(row)
            log(folder / "observations.jsonl", {"arm": arm, **row})
        if records[VISIBLE][-1]["receipts"] != records[HIDDEN][-1]["receipts"]:
            raise ValueError("Different observations in the paired conditions")
        if (
            records[DIRECT][-1]["request_sha256"]
            != records[HIDDEN][-1]["request_sha256"]
        ):
            raise ValueError("Hidden and direct extraction requests differ")
    return records


def summary(records, fixture, phase, budget=None, cap=None):
    stats = {}
    for arm, group in records.items():
        stats[arm] = {
            "native_calls": dict(Counter(k for r in group for k in r["receipts"])),
            "delivered": dict(
                Counter(k for r in group for k in r.get("delivered", {}))
            ),
            "nonempty_results": dict(
                Counter(
                    op["tool"][3:]
                    for row in group
                    for op in row["operations"]
                    if op["tool"][3:] in SOURCES
                    and op["result"]["observation"][
                        "phrases" if op["tool"] == "la_klan_phrases" else op["tool"][3:]
                    ]
                )
            ),
            "model_steps": dict(Counter(u["kind"] for r in group for u in r["usage"])),
        }
    routes = [r["routing"] for r in records[ROUTED]]
    result = {
        "status": "fixture_only" if fixture else "development_only",
        "documents": len(routes),
        "observations": stats,
        "routes": dict(
            Counter(r["selected"] if r["valid"] else "invalid" for r in routes)
        ),
    }
    if fixture:
        return result
    result["budget"] = budget
    method = records[DIRECT][0]["workflow"].get("method", "single")
    if method != "single":
        effects = {}
        for arm, group in records.items():
            before = []
            for row in group:
                first = row["draft"] if method == "critic" else row["samples"][0]
                before.append(
                    {
                        "id": row["id"],
                        "reference": row["reference"],
                        "output": first["items"],
                        "invalid": first["invalid"],
                        "score": score(
                            row["reference"],
                            list(map(tuple, first["items"])),
                            first["invalid"],
                        ),
                    }
                )
            effects[arm] = {
                "first": micro(before),
                "final_minus_first": contrast(before, group),
                "invalid_intermediate": sum(
                    sample["invalid"]
                    for r in group
                    for sample in (
                        r["samples"] if method == "consensus" else [r["draft"]]
                    )
                ),
            }
        result["revision"] = effects
    result["micro"] = {k: micro(rows) for k, rows in records.items()}
    result["effects"] = {
        name: contrast(records[a], records[b])
        for name, a, b in (
            ("visible_minus_hidden", HIDDEN, VISIBLE),
            ("visible_minus_direct", DIRECT, VISIBLE),
            ("routed_minus_direct", DIRECT, ROUTED),
            ("routed_minus_visible", VISIBLE, ROUTED),
            ("hidden_minus_direct", DIRECT, HIDDEN),
        )
    }
    # Conditional effects describe the router's chosen subset, not an independent trial.
    result["routed_subgroups"] = {}
    for key in result["routes"]:
        indices = [
            i
            for i, r in enumerate(routes)
            if (r["selected"] if r["valid"] else "invalid") == key
        ]
        result["routed_subgroups"][key] = {
            "documents": len(indices),
            **contrast(
                [records[DIRECT][i] for i in indices],
                [records[ROUTED][i] for i in indices],
            ),
        }
    costs = {k: budget["arms"][k]["search"] for k in TOOL_ARMS}
    if phase == "val" and all(not c["unconfirmed"]["calls"] for c in costs.values()):
        # Hidden observations are an experimental control, never a deployment candidate.
        candidates = {k: v for k, v in records.items() if k != HIDDEN}
        result["selection"] = portfolio(
            candidates, {k: costs[k]["reported"]["usd"] for k in candidates}, cap
        )
    return result


class Scripted(Fixture):
    def call(self, messages, arm, phase, uid, kind="extract"):
        if kind == "critique":
            self.calls += 1
            return '{"correct":false,"feedback":"offline correction path"}', {}
        if kind == "route":
            self.calls += 1
            return '{"route":"' + self.source + '"}', {}
        return super().call(messages, arm, phase, uid, kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ouroboros", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--task", choices=("ner", "re"), default="ner")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--method", choices=("single", "critic", "consensus"), default="single"
    )
    parser.add_argument("--source", choices=tuple(SOURCES), required=True)
    parser.add_argument("--menu", nargs="+", choices=tuple(SOURCES))
    parser.add_argument("--klan", type=Path)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--phase", choices=("train", "val"), default="train")
    parser.add_argument(
        "--n", type=int, default=1, help="0 = whole development partition"
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--pool-size",
        type=int,
        default=0,
        help="Optional ALLabel diversity pool on train",
    )
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--frozen-run", type=Path)
    parser.add_argument("--arm")
    parser.add_argument(
        "--paid", action="store_true", help="explicit opt-in, requires a budget file"
    )
    parser.add_argument("--budget-plan", type=Path)
    parser.add_argument("--max-calls", type=int, default=150)
    parser.add_argument("--usd", default="0.25")
    parser.add_argument(
        "--cap", help="max validation cost in USD for any selected program"
    )
    parser.add_argument("--model", default=router.MODEL)
    parser.add_argument("--provider", default=router.TAG)
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()
    manifest = read(a.data / "manifest.json")
    docs = split(a.data, a.phase, a.task)
    if a.n < 0 or a.offset < 0 or a.offset >= len(docs) or a.offset + a.n > len(docs):
        raise ValueError("Invalid document range")
    docs = docs[a.offset : a.offset + a.n if a.n else None]
    if any(not d.get("ner_ok", True) for d in docs):
        raise ValueError("Incomplete projection")
    menu = tuple(a.menu or [a.source])
    if (
        a.paid
        and "klan_phrases" in menu
        and os.getenv("LANGUAGEAGENT_LEMMATIZER") == "builtin"
    ):
        raise ValueError("KLAN phrases require pymorphy2 or Dialing")
    if "klan_phrases" in menu and not (a.klan and a.klan.is_file()):
        raise ValueError("Specify --klan")
    if any(k.startswith("russian_") for k in menu) and not (
        a.python and a.python.is_file()
    ):
        raise ValueError("Specify --python with local NLP tools")
    examples = (
        Examples(a.data, a.task, a.k, exclude=docs, pool_size=a.pool_size)
        if "examples" in menu
        else None
    )
    if examples:
        for d in docs:
            examples(public(d, a.task))
    box = Toolbox(klan=a.klan, python=a.python, examples=examples)
    if a.paid:
        if not a.budget_plan:
            raise ValueError("Specify explicit common ceilings")
        budget = load_plan(a.budget_plan, TOOL_ARMS, a.max_calls, a.usd)
        cap = money(a.cap) if a.cap is not None else budget.search.usd
        route = router.check(a.model, a.provider)
    else:
        budget = cap = None
        route = {"model": "offline/fixture", "provider": "offline"}
    plan = program(manifest, a.task, docs, not a.paid, route, a.frozen_run, a.arm)
    graphs = configurations(plan, a.source, menu, a.method)
    runtime = load_workflow(a.ouroboros)
    a.out.mkdir(parents=True, exist_ok=False)
    api = (
        router.Router(route, a.out, a.seed, a.max_calls, float(a.usd), budget=budget)
        if a.paid
        else Scripted()
    )
    api.task, api.source = a.task, a.source
    save(
        a.out / "protocol.json",
        {
            "protocol": "tool-study-v1",
            "fixture": api.fixture,
            "task": a.task,
            "upstream": UPSTREAM,
            "sources": read(
                Path(__file__).resolve().parents[1] / "configs/upstream.json"
            ),
            "main_lock_sha256": digest(
                (Path(__file__).resolve().parents[1] / "requirements.lock").read_bytes()
            ),
            "code": {
                f.name: digest(f.read_bytes())
                for f in Path(__file__).parent.glob("*.py")
            },
            "adapter_sha256": {
                module: digest(
                    (
                        Path(__file__).resolve().parents[1] / "modules" / module
                    ).read_bytes()
                )
                for module in ("critic/qa_step.py", "autosaddler/pareto.py")
            },
            "tool_versions": {
                **(morphology_sources() if "klan_phrases" in menu else {}),
                "klan_sha256": digest(a.klan.read_bytes())
                if "klan_phrases" in menu
                else None,
                "nlp_lock_sha256": digest(
                    (
                        Path(__file__).resolve().parents[1] / "requirements-tools.lock"
                    ).read_bytes()
                )
                if any(k.startswith("russian_") for k in menu)
                or (
                    "klan_phrases" in menu
                    and os.getenv("LANGUAGEAGENT_LEMMATIZER") == "pymorphy2"
                )
                else None,
            },
            "source": a.source,
            "menu": menu,
            "phase": a.phase,
            "seed": a.seed,
            "route": route,
            "ids": [d["id"] for d in docs],
            "split_sha256": manifest["splits"][a.phase]["sha256"],
            "train_sha256": manifest["splits"]["train"]["sha256"],
            "arm": a.arm,
            "plan": plan,
            "graphs": {k: g.as_dict() for k, g in graphs.items()},
            "k": a.k,
            "pool_size": a.pool_size,
            "lemmatizer": os.environ.get("LANGUAGEAGENT_LEMMATIZER", "dialing")
            if "klan_phrases" in menu
            else None,
            "cap": str(cap) if budget else None,
            "limits": budget.as_dict() if budget else None,
        },
    )
    try:
        rows = evaluate(api, runtime, docs, a.task, plan, graphs, box, a.phase, a.out)
        result = summary(
            rows, api.fixture, a.phase, api.budget_snapshot() if budget else None, cap
        )
        if "selection" in result:
            save(
                a.out / "selected.json",
                {
                    k: {"graph": graphs[k].as_dict(), "plan": plan}
                    for k in result["selection"]["selected"]
                },
            )
    except Exception as exc:
        save(
            a.out / "incomplete.json",
            {
                "error": type(exc).__name__,
                "budget": api.budget_snapshot() if budget else None,
            },
        )
        raise
    save(a.out / "summary.json", result)
    print(result["status"], result["documents"], result["routes"])


if __name__ == "__main__":
    main()
