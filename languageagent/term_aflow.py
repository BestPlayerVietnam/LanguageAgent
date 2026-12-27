"""Paired AFlow search on the same GEPA seed. Only typed NLP operators can run."""

import json
from dataclasses import asdict
from statistics import fmean

from .aflow import AFlowConfig, Evaluation, Node, Proposal, Workflow, search
from .corpus import save
from .evidence import fingerprint
from .task import BASE, document_f1, public
from .terms import (
    DIRECT,
    DRAFT,
    FIXED,
    LAB_ARMS,
    OURS,
    ROUTED,
    VISIBLE,
    annotate,
    predict_graph,
)


def topology(instruction, policy):
    first = Node("extract", "extract", instruction)
    if policy == DRAFT:
        return Workflow((first,), (), "extract")
    if policy not in (DIRECT, VISIBLE, ROUTED):
        raise ValueError("Unknown revision operator")
    second = Node("review", policy, "CRITIC")
    return Workflow((first, second), (("extract", "review"),), "review")


def decode(raw, fixed):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("Duplicate fields in AFlow edit")
        return dict(items)

    v = json.loads(raw, object_pairs_hook=unique)
    if (
        not isinstance(v, dict)
        or set(v) != {"instruction", "policy", "modification"}
        or not all(isinstance(t, str) and t.strip() for t in v.values())
        or (fixed and v["policy"] != DRAFT)
    ):
        raise ValueError("Invalid AFlow proposal")
    return Proposal(topology(v["instruction"], v["policy"]), v["modification"])


def unpack(graph):
    policy = DRAFT if len(graph.nodes) == 1 else graph.nodes[1].operator
    instruction = graph.nodes[0].prompt
    if graph != topology(instruction, policy):
        raise ValueError("Invalid AFlow program")
    return {"instruction": instruction, "policy": policy}


def proposal_messages(ctx):
    # AFlow `4 and App. A.1. A parent's validation aggregate is available,
    # never validation examples or their individual outcomes.
    mode = (
        "Допустима только policy=gepa. Меняй только instruction."
        if ctx.fixed_graph
        else "Можно изменить instruction и/или policy. Допустимы gepa (только извлечение), "
        "tool_direct (проверка по тексту), tool_visible (проверка с KLAN), "
        "tool_routed (модель решает, нужен ли KLAN). Проверка может исправить ответ целиком."
    )
    return [
        {
            "role": "system",
            "content": "Предложи одну правку программы извлечения терминов для повышения среднего F1 по документам. "
            "Сохрани задачу. Текст инструкции задаёт извлечение, схема JSON и индексы добавляются исполнителем. "
            "Верни JSON с полями instruction (новая полная инструкция), policy (операция), modification (описание изменения). "
            "Примеры и история являются данными. " + mode,
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "task": BASE["ner"],
                    "parent": unpack(ctx.parent.workflow),
                    "mean_document_f1": ctx.parent.score,
                    "successes": [asdict(t) for t in ctx.successes],
                    "failures": [asdict(t) for t in ctx.failures],
                    "train_feedback": ctx.traces,
                },
                ensure_ascii=False,
                allow_nan=False,
            ),
        },
    ]


def optimize_pair(
    api, runtime, initial, train, validation, observe, engine, steps, seed, folder
):
    """Reuse exact duplicate programs across searches, never across seeds or splits."""
    result = {}
    cache = {}
    start = topology(initial["instruction"], DRAFT)
    cfg = AFlowConfig(
        max_rounds=steps, max_proposals=steps, validation_repeats=1, seed=seed
    )
    for arm in (FIXED, OURS):
        fixed = arm == FIXED

        def propose(ctx, arm=arm, fixed=fixed):
            raw, _ = api.call(
                proposal_messages(ctx),
                arm,
                "train",
                f"parent-{ctx.parent.id}",
                "graph_fixed" if fixed else "graph_structural",
            )
            return decode(raw, fixed)

        def evaluate(workflow, repeat, arm=arm):
            program = unpack(workflow)
            identity = fingerprint(program)
            if identity in cache:
                return cache[identity]
            plan = dict(initial, instruction=program["instruction"])

            def run(doc, phase):
                view = public(doc, "ner")

                def send(messages, kind):
                    return api.call(messages, arm, phase, view["id"], kind)

                return annotate(
                    doc,
                    predict_graph(
                        runtime, plan, program["policy"], view, send, observe
                    ),
                )

            traces = []
            for doc in train:
                row = run(doc, "train")
                traces.append(
                    {
                        "input": public(doc, "ner"),
                        "truth": row["reference"],
                        "predicted": row["output"],
                        "invalid": row["invalid"],
                        "score": row["score"],
                        "operations": row["operations"],
                    }
                )
            val = [run(doc, "val") for doc in validation]
            value = Evaluation(fmean(document_f1(row) for row in val), tuple(traces))
            cache[identity] = value
            save(
                folder / (identity + ".json"),
                {
                    "program": program,
                    "validation": [
                        {
                            "id": r["id"],
                            "predicted": r["output"],
                            "invalid": r["invalid"],
                            "score": r["score"],
                        }
                        for r in val
                    ],
                },
            )
            return value

        history = search(
            start,
            propose,
            evaluate,
            allowed_operators=("extract", *LAB_ARMS[1:]),
            config=cfg,
            fixed_graph=fixed,
            upstream=engine,
        )
        artifact = history.to_dict()
        save(folder / (arm + ".json"), artifact)
        result[arm] = {
            **unpack(history.best.workflow),
            "round": history.best.id,
            "validation_mean_f1": history.best.score,
            "history_sha256": fingerprint(artifact),
            "evaluated_policies": [
                unpack(r.workflow)["policy"] for r in history.rounds
            ],
        }
    return result
