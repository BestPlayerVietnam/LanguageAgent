"""Closed graph language. Only the graph and skill names below can be executed."""

import json
import re
from copy import deepcopy
from dataclasses import asdict, dataclass

from languageagent.aflow import Node, Workflow
from languageagent.task import BASE, parse
from languageagent.term_format import INTEGER, decode_spans
from languageagent.term_transport import request_body

ID_LIST = rf"^\[({INTEGER}(,{INTEGER})*)?\]$"
PACKS = ("off", "basic", "domain")
SHAPES = ("mark", "catalog", "replicas", "specialists", "cascade")
OPERATORS = ("mark", "catalog", "replica", "semantic", "linguist", "verifier")
BASELINE = BASE["ner"]
SKILLS = {
    "mark": ("scientific_terminology", "span_annotation"),
    "semantic": ("scientific_terminology", "span_annotation", "ontology_reasoning"),
    "replica": ("scientific_terminology", "span_annotation"),
    "linguist": ("russian_morphology", "span_annotation", "scientific_terminology"),
    "catalog": ("russian_morphology", "span_annotation", "scientific_terminology"),
    "verifier": (
        "candidate_verification",
        "annotation_consistency",
        "scientific_terminology",
    ),
}
NAMES = tuple(sorted(set().union(*SKILLS.values())))


def bindings(role, pack):
    if pack == "off":
        return ()
    if pack == "basic":
        return ("scientific_terminology",)
    if pack != "domain":
        raise ValueError("Unknown pack")
    return SKILLS[role]


@dataclass(frozen=True)
class Program:
    shape: str
    pack: str = "off"
    instruction: str = BASELINE

    def __post_init__(self):
        if (
            self.shape not in (*SHAPES, "single", "index", "raw_index")
            or self.pack not in PACKS
        ):
            raise ValueError("Unknown program")
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValueError("Empty instruction")
        if self.shape in ("index", "raw_index") and self.pack != "off":
            raise ValueError("Index controls have no skills")

    def graph(self):
        def node(name, role):
            return Node(
                name,
                role,
                json.dumps(
                    {
                        "instruction": self.instruction,
                        "pack": self.pack,
                        "skills": bindings(role, self.pack),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            )

        if self.shape not in SHAPES:
            raise ValueError("Control only")
        if self.shape in ("mark", "catalog"):
            return Workflow((node("first", self.shape),), (), "first")
        pair = (
            ("replica", "replica")
            if self.shape == "replicas"
            else ("semantic", "linguist")
        )
        edges = (("first", "check"), ("second", "check"))
        if self.shape == "cascade":
            edges += (("first", "second"),)
        return Workflow(
            (
                node("first", pair[0]),
                node("second", pair[1]),
                node("check", "verifier"),
            ),
            edges,
            "check",
        )

    @classmethod
    def from_graph(cls, graph):
        settings = json.loads(graph.nodes[0].prompt)
        for shape in SHAPES:
            p = cls(shape, settings["pack"], settings["instruction"])
            if p.graph() == graph:
                return p
        raise ValueError("Unrecognized graph")


def arms(learned):
    return {
        "llm": Program("raw_index"),
        "ouroboros": Program("index"),
        "mark": Program("mark"),
        "catalog": Program("catalog"),
        "mark_skills": Program("mark", "domain"),
        "single_review": Program("single"),
        "replicas": Program("replicas"),
        "specialists": Program("specialists"),
        "specialists_skills": Program("specialists", "domain"),
        "gepa": Program("mark", instruction=learned["gepa"]),
        "fixed": Program(**learned["fixed"]),
        "ours": Program(**learned["ours"]),
    }


def unique(fields):
    if len(dict(fields)) != len(fields):
        raise ValueError("Duplicate JSON key")
    return dict(fields)


def unpack_answer(raw, kind, view, candidates=()):
    if kind == "index":
        return parse(decode_spans(raw), view, "ner", "span")
    if kind == "mark":
        # Ignore only whitespace between existing tokens. Never realign, guess or repair.
        source = " ".join(view["tokens"])
        if "@@" in source or "##" in source:
            raise ValueError("Delimiter collision")
        words = raw.replace("@@", " @@ ").replace("##", " ## ").split()
        spans = []
        start = None
        pos = 0
        for word in words:
            if word == "@@" and start is None:
                start = pos
            elif word == "##" and start is not None and start < pos:
                spans.append((start, pos))
                start = None
            elif pos < len(view["tokens"]) and word == view["tokens"][pos]:
                pos += 1
            else:
                return [], 1
        return (spans, 0) if start is None and pos == len(view["tokens"]) else ([], 1)
    if kind != "select":
        raise ValueError("Unknown operation")
    try:
        value = json.loads(raw, object_pairs_hook=unique)
        if (
            not isinstance(value, dict)
            or set(value) != {"ids"}
            or not isinstance(value["ids"], str)
            or not re.fullmatch(ID_LIST, value["ids"])
        ):
            return [], 1
    except ValueError:
        return [], 1
    output = []
    try:
        indices = json.loads(value["ids"])
    except ValueError:
        return [], 1
    for i in indices:
        if type(i) is int and 0 <= i < len(candidates):
            output.append(tuple(candidates[i]))
    return output, len(indices) - len(output)


def schema(name, fields):
    return {
        "type": "json_schema",
        "json_schema": {
            "strict": True,
            "name": name,
            "schema": {
                "type": "object",
                "properties": fields,
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }


def payload(route, messages, kind, seed):
    # Retain the paired study's transport parameters for all roles, including editors.
    if kind == "index":
        return request_body(route, messages, "extract", seed)
    body = request_body(route, deepcopy(messages), "reflect", seed)
    st = {"type": "string"}
    if kind == "select":
        body["response_format"] = schema(
            "selection", {"ids": {"type": "string", "pattern": ID_LIST}}
        )
    elif kind in ("fixed", "ours"):
        body["response_format"] = schema(
            "program",
            {
                "instruction": st,
                "shape": dict(st, enum=["mark"] if kind == "fixed" else list(SHAPES)),
                "pack": dict(st, enum=["off"] if kind == "fixed" else list(PACKS)),
                "modification": st,
            },
        )
    elif kind not in ("mark", "reflect"):
        raise ValueError("Unknown op")
    return body


def proposal_messages(ctx):
    current = asdict(Program.from_graph(ctx.parent.workflow))
    modes = (
        "Разрешены только shape=mark и pack=off. Меняй инструкцию."
        if ctx.fixed_graph
        else "Выбери shape. mark — разметка текста, catalog — выбор из фраз KLAN, replicas — два независимых разметчика и проверяющий, "
        "specialists — независимые семантический разметчик и лингвист KLAN с общей проверкой, cascade — лингвист также видит разметку первого. "
        "Выбери pack. off — без навыков, basic — терминология, domain — профильные навыки по ролям."
    )
    return [
        {
            "role": "system",
            "content": "Оптимизируй средний F1 точных границ терминов. "
            + modes
            + " Верни полную краткую инструкцию instruction по-русски без примеров, данных, ссылок, требований к формату или внешним ресурсам. "
            "Поле modification описывает изменение. Поля shape и pack задают исполнителей и состав навыков.",
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "parent": current,
                    "mean_f1": ctx.parent.score,
                    "feedback": ctx.traces,
                    "positive": [asdict(t) for t in ctx.successes],
                    "other": [asdict(t) for t in ctx.failures],
                },
                ensure_ascii=False,
            ),
        },
    ]
