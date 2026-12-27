"""Deeper self-optimization with matching three-turn data paths."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from statistics import fmean
from threading import BoundedSemaphore, Event

from experiments.roles.program import BASELINE, PACKS, Program, schema, unique
from experiments.roles.search import Reflection, assess, numeric
from experiments.roles.transport import require
from languageagent.aflow import AFlowConfig, Evaluation, Proposal, load_aflow, search
from languageagent.corpus import save
from languageagent.evidence import fingerprint
from languageagent.optimize import gepa_search
from languageagent.task import document_f1, public
from languageagent.term_transport import request_body

from .sequence import SequenceJournal
from .team import GRAPHS


class SearchJournal(SequenceJournal):
    def __init__(self, root, protocol, key, loop, *, readonly=False):
        super().__init__(root, protocol, key, loop, readonly=readonly)
        self.workers = protocol.get("document_workers", 1)
        require(
            type(self.workers) is int and self.workers > 0,
            "Expected positive concurrency",
        )
        self.slots = BoundedSemaphore(max(2, self.workers))
        self.failed = Event()

    def request(self, event, body, fake):
        with self.slots:
            require(
                not self.failed.is_set(),
                "Sibling request failed; check pending receipts",
            )
            try:
                return super().request(event, body, fake)
            except Exception:
                self.failed.set()
                raise

    def ordered(self, fn, items):
        # Only schedule independent documents. Return them in optimizer input order.
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(fn, items))

    def ask(self, messages, kind, phase, arm, uid, slot):
        require(
            phase == "edit"
            and uid == "edit"
            and (arm, kind)
            in {("gepa", "reflect"), ("fixed", "fixed"), ("ours", "ours")},
            "Unexpected mutation",
        )
        event = {"phase": phase, "arm": arm, "uid": uid, "slot": slot}
        body = request_body(self.route, messages, "reflect", self.seed)
        body["frequency_penalty"] = 0
        fake = "```\n" + BASELINE + " Правка " + slot + "\n```"
        if kind != "reflect":
            fixed = kind == "fixed"
            st = {"type": "string"}
            body["response_format"] = schema(
                "program",
                {
                    "instruction": st,
                    "shape": {**st, "enum": ["replicas"] if fixed else list(GRAPHS)},
                    "pack": {**st, "enum": ["off"] if fixed else list(PACKS)},
                    "modification": st,
                },
            )
            fake = json.dumps(
                {
                    "instruction": BASELINE + " Правка " + slot,
                    "shape": "replicas" if fixed else "specialists",
                    "pack": "off" if fixed else "domain",
                    "modification": "fixture " + slot,
                }
            )
        return self.request(event, body, fake)


class ThreeTurnReflection(Reflection):
    """Keep the GEPA train boundary, evaluating every candidate with all three calls."""

    def evaluate(self, arm, phase, plan, docs):
        require(phase in ("train", "val"), "Unregistered GEPA phase")
        program = Program("replicas", instruction=plan["instruction"])
        batch = list(docs)
        unique_docs = {d["id"]: d for d in batch}
        source = "fit" if phase == "train" else "inner"
        rows = self.team.api.ordered(
            lambda d: self.eval_one(program, d, source), unique_docs.values()
        )
        indexed = dict(zip(unique_docs, rows, strict=True))
        return [indexed[d["id"]] for d in batch]


def propose_messages(ctx):
    allowed = (
        "Меняй только инструкцию. shape=replicas, pack=off."
        if ctx.fixed_graph
        else "Выбери структуру. replicas — два разметчика, specialists — семантический и "
        "лингвистический разметчики, cascade — лингвист дополнительно видит первый ответ. "
        "В конце всегда проверяющий. Выбери pack. off — нет навыков, basic — терминология, "
        "domain — предметные навыки по ролям."
    )
    return [
        {
            "role": "system",
            "content": "Оптимизируй средний F1 точных границ научных терминов. "
            + allowed
            + " Вторая и третья операции видят подсказки KLAN. Напиши instruction "
            "по-русски без примеров и требований к формату. Опиши изменение в modification.",
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "parent": asdict(Program.from_graph(ctx.parent.workflow)),
                    "score": ctx.parent.score,
                    "feedback": ctx.traces,
                    "success": [asdict(x) for x in ctx.successes],
                    "other": [asdict(x) for x in ctx.failures],
                },
                ensure_ascii=False,
            ),
        },
    ]


def optimize(team, dest, parts, cfg):
    fit, inner, val = parts
    dest.mkdir(parents=True, exist_ok=True)
    adapter = ThreeTurnReflection(team, dest)
    seed = cfg["seed"]
    result = gepa_search(
        adapter, fit, inner, seed, cfg["gepa_edits"], trace_builder=numeric
    )
    require(adapter.edits == cfg["gepa_edits"], "Incomplete GEPA search")
    learned = {"gepa": result["instruction"]}
    initial = Program("replicas", instruction=learned["gepa"]).graph()
    config = AFlowConfig(
        max_rounds=cfg["aflow_edits"],
        max_proposals=cfg["aflow_edits"],
        validation_repeats=1,
        seed=seed,
    )
    cache = {}

    def evaluate(graph, repeat):
        program = Program.from_graph(graph)
        if program not in cache:
            traces = []
            scores = []
            ident = fingerprint(asdict(program))

            def one(item):
                phase, d = item
                row = assess(d, team.run(program, public(d, "ner"), phase, ident))
                save(dest / "graphs" / ident / (d["id"] + ".json"), row)
                return row

            jobs = [
                (phase, d)
                for phase, group in (("graph_fit", fit), ("validation", val))
                for d in group
            ]
            for (phase, d), row in zip(jobs, team.api.ordered(one, jobs), strict=True):
                if phase == "graph_fit":
                    traces.append(numeric("ner", d, row))
                else:
                    scores.append(document_f1(row))
            cache[program] = Evaluation(fmean(scores), tuple(traces))
        return cache[program]

    for arm in ("fixed", "ours"):
        count = 0

        def propose(ctx, arm=arm):
            nonlocal count
            count += 1
            raw, _ = team.api.ask(
                propose_messages(ctx), arm, "edit", arm, "edit", str(count)
            )
            obj = json.loads(raw, object_pairs_hook=unique)
            require(
                set(obj) == {"shape", "pack", "instruction", "modification"}
                and all(type(v) is str and v.strip() for v in obj.values())
                and obj["shape"] in GRAPHS,
                "Malformed edit",
            )
            if arm == "fixed":
                require(
                    (obj["shape"], obj["pack"]) == ("replicas", "off"),
                    "Graph change in fixed arm",
                )
            change = obj.pop("modification")
            return Proposal(Program(**obj).graph(), change)

        history = search(
            initial,
            propose,
            evaluate,
            allowed_operators=("replica", "semantic", "linguist", "verifier"),
            config=config,
            fixed_graph=arm == "fixed",
            upstream=load_aflow(),
        )
        require(count == cfg["aflow_edits"], "Unequal proposal counts")
        save(dest / (arm + ".json"), history.to_dict())
        learned[arm] = asdict(Program.from_graph(history.best.workflow))
    return learned
