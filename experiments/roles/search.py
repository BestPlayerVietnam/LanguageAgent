"""Real GEPA and AFlow, with a numeric-only feedback boundary."""

import json
from dataclasses import asdict
from statistics import fmean

from languageagent.aflow import AFlowConfig, Evaluation, Proposal, load_aflow, search
from languageagent.corpus import save
from languageagent.evidence import fingerprint
from languageagent.optimize import gepa_search
from languageagent.task import document_f1, public, score

from .program import OPERATORS, Program, proposal_messages, unique


def assess(doc, row):
    if row["id"] != doc["id"]:
        raise ValueError("Wrong document")
    row["score"] = score(
        [tuple(t) for t in doc["terms"]],
        list(map(tuple, row["output"])),
        row["invalid"],
    )
    return row


def numeric(task, doc, row):
    # Never project tokens, spans, IDs, operator traces, or labels into an editor.
    return {
        "tp": row["score"]["tp"],
        "fp": row["score"]["fp"],
        "fn": row["score"]["fn"],
        "invalid": row["invalid"],
        "f1": document_f1(row),
    }


class Reflection:
    task = "ner"

    def __init__(self, team, folder):
        self.team = team
        self.folder = folder
        self.api = self
        self.edits = 0
        self.seen = {}

    def evaluate(self, arm, phase, plan, docs):
        p = Program("mark", instruction=plan["instruction"])
        return [
            self.eval_one(p, d, "fit" if phase == "train" else "inner") for d in docs
        ]

    def eval_one(self, p, d, phase):
        key = (p, d["id"], phase)
        if key not in self.seen:
            row = assess(
                d,
                self.team.execute(
                    p, public(d, "ner"), phase, "gepa-" + fingerprint(asdict(p))
                ),
            )
            self.seen[key] = row
            save(
                self.folder
                / "evaluations"
                / (fingerprint(key[1:] + (asdict(p),)) + ".json"),
                row,
            )
        return self.seen[key]

    def call(self, messages, arm, phase, uid, kind):
        if (arm, phase, uid, kind) != ("gepa", "train", "edit", "reflect"):
            raise ValueError("Wrong optimizer turn")
        self.edits += 1
        wrapper = {
            "role": "system",
            "content": "Улучши только семантическую инструкцию по извлечению научных терминов. Учитывай представленные численные ошибки. Напиши её по-русски, без примеров, образцов ответов, упоминаний источников или требований к формату. Формат задаётся отдельно.",
        }
        raw, _ = self.team.api.ask(
            [wrapper, *messages], "reflect", "edit", "gepa", "edit", str(self.edits)
        )
        return raw, {}


def optimize(team, folder, parts, cfg):
    folder.mkdir(parents=True, exist_ok=True)
    fit, inner, val = parts
    adapter = Reflection(team, folder)
    seed = cfg["seed"]
    plan = gepa_search(
        adapter, fit, inner, seed, cfg["gepa_edits"], trace_builder=numeric
    )
    if adapter.edits != cfg["gepa_edits"]:
        raise ValueError("Incomplete GEPA")
    instruction = plan["instruction"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Empty GEPA program")
    initial = Program("mark", instruction=instruction).graph()
    result = {"gepa": instruction}
    upstream = load_aflow()
    config = AFlowConfig(
        max_rounds=cfg["aflow_edits"],
        max_proposals=cfg["aflow_edits"],
        validation_repeats=1,
        seed=seed,
    )
    cache = {}

    def evaluate(graph, repeat):
        p = Program.from_graph(graph)
        if p not in cache:
            tag = fingerprint(asdict(p))
            traces = []
            values = []
            for phase, docs in [("graph_fit", fit), ("validation", val)]:
                for doc in docs:
                    row = assess(doc, team.execute(p, public(doc, "ner"), phase, tag))
                    save(folder / "graphs" / tag / (doc["id"] + ".json"), row)
                    if phase == "graph_fit":
                        traces.append(numeric("ner", doc, row))
                    else:
                        values.append(document_f1(row))
            cache[p] = Evaluation(fmean(values), tuple(traces))
        return cache[p]

    for arm in ("fixed", "ours"):
        number = 0

        def propose(ctx, arm=arm):
            nonlocal number
            number += 1
            raw, _ = team.api.ask(
                proposal_messages(ctx), arm, "edit", arm, "edit", str(number)
            )
            obj = json.loads(raw, object_pairs_hook=unique)
            if set(obj) != {"shape", "pack", "instruction", "modification"} or not all(
                isinstance(t, str) and t.strip() for t in obj.values()
            ):
                raise ValueError("Invalid graph edit")
            note = obj.pop("modification")
            if arm == "fixed" and (obj["shape"], obj["pack"]) != ("mark", "off"):
                raise ValueError("Non-fixed proposal")
            return Proposal(Program(**obj).graph(), note)

        history = search(
            initial,
            propose,
            evaluate,
            allowed_operators=OPERATORS,
            config=config,
            fixed_graph=arm == "fixed",
            upstream=upstream,
        )
        if number != cfg["aflow_edits"]:
            raise ValueError("Incomplete AFlow")
        save(folder / (arm + ".json"), history.to_dict())
        result[arm] = asdict(Program.from_graph(history.best.workflow))
    return result
