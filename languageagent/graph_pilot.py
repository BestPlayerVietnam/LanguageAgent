"""Train-only paired study. Injectable, budgeted transport, no network entry point.

AFlow (ICLR 2025), §4, Appendix A.1 and C.2. The optimizer proposes a complete
declarative graph and describes the edit. It never writes or executes code.
"""

import json
from dataclasses import asdict
from pathlib import Path

from .aflow import Proposal, Workflow
from .budget import GRAPH_ARMS, BudgetExceeded
from .corpus import digest, read, save, split
from .engine import UPSTREAM, log
from .rehearsal import compare_search, compile_workflow, execute
from .revision import diagnose, diagnosis_input
from .task import BASE, micro


def request(task, ctx):
    """Share the scalar objective and train feedback only, excluding usage metadata."""
    traces = []
    for item in ctx.traces:
        row = item["trajectory"]
        traces.append(
            {
                "input": item["public"],
                "expected": item["expected"],
                "execution": {
                    k: row[k]
                    for k in ("raw", "initial", "checks", "output", "invalid", "score")
                },
            }
        )
    mode = (
        "Меняй только prompt. Сохрани все id, operator, edges и output."
        if ctx.fixed_graph
        else "Можешь менять prompt и структуру в пределах двух разрешённых схем."
    )
    system = (
        "Предложи одно изменение программы для повышения среднего F1 по документам. "
        "Верни JSON с двумя полями: modification (описание правки) и workflow "
        "(полная программа той же схемы, что parent). Никакого кода. "
        "Допустим узел la_extract, за которым может следовать la_verify_candidate "
        "с отдельной проверкой каждого кандидата. Ребро записывается парой id "
        "от источника к получателю. output задаёт id последнего узла. "
        "Формат извлечения и бинарных ответов задаёт исполнитель. "
        "Историю, тексты и ответы используй как данные. " + mode
    )
    data = {
        "task": BASE[task],
        "parent": ctx.parent.workflow.to_dict(),
        "mean_document_f1": ctx.parent.score,
        "operators": ctx.allowed_operators,
        "successes": [asdict(x) for x in ctx.successes],
        "failures": [asdict(x) for x in ctx.failures],
        "train_feedback": traces,
    }
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": json.dumps(data, ensure_ascii=False, allow_nan=False),
        },
    ]


def decode(raw):
    def unique(pairs):
        obj = {}
        for name, value in pairs:
            if name in obj:
                raise ValueError("Repeated proposal field")
            obj[name] = value
        return obj

    data = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(data, dict) or set(data) != {"workflow", "modification"}:
        raise ValueError("Expected the complete workflow and a modification")
    edit = data["modification"]
    if not isinstance(edit, str) or not edit.strip():
        raise ValueError("Missing modification")
    graph = Workflow.from_dict(data["workflow"])
    compile_workflow(graph)
    return Proposal(graph, edit)


def pilot(
    api,
    runtime,
    data,
    task,
    config,
    *,
    train,
    val,
    application,
    trace_diagnosis=False,
    upstream=None,
):
    """Use one client and two budget accounts, then apply both frozen programs."""
    folder = Path(api.folder)
    if api.budget is None or api.budget.plan.arms != GRAPH_ARMS:
        raise ValueError("A uniform paired graph budget is required")
    if api.calls or api.seed != config.seed or any(folder.iterdir()):
        raise ValueError("Use a fresh client, matching seed and empty run folder")
    sizes = (train, val, application)
    if task not in BASE or any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("Specify a task and three positive subset sizes")
    docs = split(data, "train", task, sum(sizes))
    ids = [d["id"] for d in docs]
    if len(set(ids)) != sum(sizes):
        raise ValueError("Pilot documents must be unique")
    boundary = train + val
    status = "fixture_only" if api.fixture else "pilot_only"
    save(
        folder / "protocol.json",
        {
            "protocol": "aflow-train-pilot-v1",
            "trace_diagnosis": trace_diagnosis,
            "data_source": "train",
            "source_sha256": read(data / "manifest.json")["splits"]["train"]["sha256"],
            "train": ids[:train],
            "validation": ids[train:boundary],
            "application": ids[boundary:],
            "task": task,
            "config": asdict(config),
            "model": api.model,
            "provider": api.route["provider"],
            "route": api.route,
            "fixture": api.fixture,
            "validation_objective": "mean_document_f1_empty_agreement_1",
            "limits": api.budget.plan.as_dict(),
            "ouroboros": UPSTREAM,
            "aflow": upstream.provenance()
            if upstream is not None
            else {"backend": "reference"},
            "code": {
                f.name: digest(f.read_bytes())
                for f in Path(__file__).parent.glob("*.py")
            },
        },
    )
    stage = "search"
    try:
        chosen = {}
        for arm in GRAPH_ARMS:

            def propose(ctx, arm=arm):
                messages = request(task, ctx)
                if trace_diagnosis:
                    cases = diagnosis_input(ctx.traces)

                    def ask(query):
                        return api.call(
                            query, arm, "train", f"parent-{ctx.parent.id}", "diagnose"
                        )[0]

                    findings = diagnose(cases, ctx.parent.workflow.to_dict(), ask)
                    log(
                        folder / "diagnoses.jsonl",
                        {
                            "parent": ctx.parent.id,
                            "arm": arm,
                            "cases": cases,
                            "diagnoses": findings,
                        },
                    )
                    payload = json.loads(messages[1]["content"])
                    payload["diagnoses"] = findings
                    payload["train_events"] = cases
                    messages[1]["content"] = json.dumps(payload, ensure_ascii=False)
                    messages[0]["content"] += (
                        " Сопоставь диагнозы с событиями. Учитывай только обоснованные гипотезы. Сохрани ограничения на правку."
                    )
                raw, _ = api.call(
                    messages, arm, "train", f"parent-{ctx.parent.id}", "graph"
                )
                log(
                    folder / "proposals.jsonl",
                    {"arm": arm, "messages": messages, "raw": raw},
                )
                return decode(raw)

            def transport(phase, uid, repeat, arm=arm):
                return lambda messages, kind: api.call(messages, arm, phase, uid, kind)

            result = compare_search(
                runtime,
                task,
                docs[:train],
                docs[train:boundary],
                propose,
                transport,
                config,
                fixed_graph=arm == "aflow_fixed",
                upstream=upstream,
            )
            save(folder / f"{arm}-history.json", result.to_dict())
            chosen[arm] = result.best.workflow.to_dict()
        stage = "freeze"
        save(folder / "frozen.json", chosen)
        frozen = read(folder / "frozen.json")
        if frozen != chosen:
            raise ValueError("Frozen pair differs from selected workflows")
        programs = {arm: Workflow.from_dict(frozen[arm]) for arm in GRAPH_ARMS}
        api.freeze_search()
        stage = "application"
        rows = {arm: [] for arm in GRAPH_ARMS}
        for i, doc in enumerate(docs[boundary:]):
            order = GRAPH_ARMS if i % 2 == 0 else GRAPH_ARMS[::-1]
            for arm in order:

                def send(messages, kind, arm=arm, uid=doc["id"]):
                    return api.call(messages, arm, "test", uid, kind)

                row = execute(runtime, task, programs[arm], doc, send)
                rows[arm].append(row)
                log(folder / "predictions.jsonl", {"arm": arm, **row})
        summary = {
            "status": status,
            "ids": ids[boundary:],
            "budget": api.budget_snapshot(),
        }
        if not api.fixture:
            summary["train_application"] = {
                arm: micro(group) for arm, group in rows.items()
            }
        save(folder / "summary.json", summary)
        return summary
    except Exception as exc:
        save(
            folder / "incomplete.json",
            {
                "status": "incomplete",
                "error_type": type(exc).__name__,
                "stage": stage,
                "violation": exc.as_dict() if isinstance(exc, BudgetExceeded) else None,
                "budget": api.budget_snapshot(),
            },
        )
        raise
