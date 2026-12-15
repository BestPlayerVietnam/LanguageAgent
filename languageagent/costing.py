"""Offline scenarios for the eight main methods and one paired AFlow pilot."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from .budget import MINIBATCH_SIZE, count, money, price
from .optimize import ARMS, CONTROLS, SEARCH_ARMS, VERIFIED_ARMS, base, feedback
from .task import gold, parse, prompt, public, score
from .verification import question

ARMS_WITH_EDIT = (*ARMS, *CONTROLS, "one_edit")
PROTOCOLS = (
    ("main_once", 4, 4, 8, 3, 1),
    ("main_three_repeats", 4, 4, 8, 3, 3),
    ("train_calibration", 4, 2, 2, 1, 1),
)
YES = '{"answer":"YES"}'


@dataclass(frozen=True)
class Footprint:
    calls: int
    mean_input: float
    mean_output: float
    max_input: int


def _footprint(samples):
    if not samples:
        return Footprint(0, 0, 0, 0)
    inputs, outputs = zip(*samples, strict=True)
    return Footprint(len(samples), mean(inputs), mean(outputs), max(inputs))


def _messages(rendered):
    return (
        [{"role": "user", "content": rendered}]
        if isinstance(rendered, str)
        else rendered
    )


def _render(instruction, traces):
    from gepa.strategies.instruction_proposal import InstructionProposalSignature

    return _messages(
        InstructionProposalSignature.prompt_renderer(
            {
                "current_instruction_doc": instruction,
                "dataset_with_feedback": traces,
            }
        )
    )


def _sample_traces(docs, traces, instruction, batch_size, measure, module=None):
    observations = []
    for start in range(len(docs)):
        examples = [traces[(start + i) % len(docs)] for i in range(batch_size)]
        if module is not None:
            examples = [{"module": module, "trace": example} for example in examples]
        observations.append(
            (measure(_render(instruction, examples)), measure(instruction))
        )
    return _footprint(observations)


def measure_train(
    documents,
    task,
    tokenize,
    *,
    one_edit_train=4,
    message_overhead=0,
    ouro_overhead=0,
):
    """Size real templates around gold-format responses from train, without a model."""
    if task not in ("ner", "re"):
        raise ValueError("task must be ner or re")
    count(one_edit_train, "one-edit train", 1)
    count(message_overhead, "message overhead")
    count(ouro_overhead, "Ouroboros overhead")
    docs = [doc for doc in documents if task == "ner" or doc.get("re_ok", True)]
    if not docs:
        raise ValueError(f"no eligible train documents for {task}")

    def measure(data):
        if isinstance(data, str):
            return tokenize(data)
        return sum(tokenize(item["content"]) + message_overhead for item in data)

    direct, verified = base(task), base(task, verified=True)
    extract_samples, verify_samples, traces, verified_traces, counts = (
        [],
        [],
        [],
        [],
        [],
    )
    for doc in docs:
        view = public(doc, task)
        expected = gold(doc, task)
        rendered = json.dumps(
            {"items": expected}, ensure_ascii=False, separators=(",", ":")
        )
        candidates, invalid = parse(rendered, view, task, direct["format"])
        counts.append(len(candidates))
        extract_samples.append((measure(prompt(view, task, direct)), measure(rendered)))
        checks = []
        for candidate in candidates:
            verify_samples.append(
                (
                    measure(question(task, view, candidate, verified["verifier"]))
                    + ouro_overhead,
                    measure(YES),
                )
            )
            checks.append({"candidate": candidate, "answer": YES, "keep": True})
        result = {
            "initial": candidates,
            "checks": [],
            "output": candidates,
            "score": score(expected, candidates, invalid),
        }
        traces.append(feedback(task, doc, result))
        verified_traces.append(feedback(task, doc, {**result, "checks": checks}))

    extract = _footprint(extract_samples)
    return {
        "documents": len(docs),
        "candidates_total": sum(counts),
        "candidates_per_document": mean(counts),
        "candidate_frequency": dict(sorted(Counter(counts).items())),
        "footprints": {
            "extract": extract,
            "extract_ouro": _footprint(
                [(tokens + ouro_overhead, out) for tokens, out in extract_samples]
            ),
            "verify": _footprint(verify_samples),
            "reflect_plain": _sample_traces(
                docs,
                traces,
                direct["instruction"],
                MINIBATCH_SIZE,
                measure,
                "instruction",
            ),
            "reflect_verified": _sample_traces(
                docs,
                verified_traces,
                direct["instruction"],
                MINIBATCH_SIZE,
                measure,
                "instruction",
            ),
            "reflect_verifier": _sample_traces(
                docs,
                verified_traces,
                verified["verifier"],
                MINIBATCH_SIZE,
                measure,
                "verifier",
            ),
            "reflect_one_edit": _sample_traces(
                docs, traces, direct["instruction"], one_edit_train, measure
            ),
        },
    }


def ouroboros_overhead(repo, tokenize, message_overhead):
    """Count closed-loop host context using synthetic messages and a fake transport."""
    from .engine import load_loop

    messages = [
        {"role": "system", "content": "Sample instructions"},
        {"role": "user", "content": "Sample body."},
    ]
    received = []

    def capture(rows):
        received.extend(rows)
        return YES, {}

    load_loop(repo)(messages, capture, "offline-fixture")

    def total(rows):
        return sum(tokenize(row["content"]) + message_overhead for row in rows)

    added = total(received) - total(messages)
    if added < 0:
        raise ValueError("The closed loop shortened the synthetic prompt")
    return added


def _units(arm, stage, train, val, test, steps, accepted):
    if stage == "application":
        return test, ()
    if arm == "one_edit":
        return train, (("reflect_one_edit", 1),)
    if arm not in SEARCH_ARMS:
        return 0, ()
    doc_calls = val + steps * 2 * MINIBATCH_SIZE + accepted * val
    if arm == "ours":
        return doc_calls, (
            ("reflect_verified", (steps + 1) // 2),
            ("reflect_verifier", steps // 2),
        )
    ref = "reflect_verified" if arm == "extract_only" else "reflect_plain"
    return doc_calls, ((ref, steps),)


def project(profile, protocol, *, candidates, accepted, completion="proxy"):
    """Apply budget.py's count formulas to request-specific mean token lengths."""
    name, train, val, test, steps, repeats = protocol
    for value, label in (
        (train, "train"),
        (val, "val"),
        (test, "test"),
        (steps, "steps"),
        (repeats, "repeats"),
    ):
        count(value, label, 1)
    count(accepted, "accepted")
    if accepted > steps:
        raise ValueError("accepted proposals must not exceed configured steps")
    if candidates is None:
        candidates = profile["candidates_per_document"]
        candidate_source = "train_gold"
    else:
        count(candidates, "candidates")
        candidate_source = "fixed"
    if completion not in ("proxy", "cap"):
        raise ValueError("completion must be proxy or cap")
    footprints = profile["footprints"]
    if candidates and not footprints["verify"].calls:
        raise ValueError("train has no annotated candidates for sizing a verification")

    def totals(entries):
        entries = tuple(entries)
        return {
            name: round(sum(row[name] for row in entries), 6)
            for name in ("calls", "input_tokens", "output_tokens")
        }

    per_arm = {}
    by_kind = {}
    for arm in ARMS_WITH_EDIT:
        per_arm[arm] = {}
        for stage in ("search", "application"):
            doc_calls, ref_calls = _units(arm, stage, train, val, test, steps, accepted)
            ext = "extract" if arm in ("llm", "gepa", "one_edit") else "extract_ouro"
            kinds = [(ext, doc_calls), *ref_calls]
            if arm in VERIFIED_ARMS:
                kinds.append(("verify", doc_calls * candidates))
            entries = {}
            for kind, volume in kinds:
                footprint = footprints[kind]
                cap = 512 if kind.startswith("reflect") else 768
                entries[kind] = {
                    "calls": volume * repeats,
                    "input_tokens": volume * repeats * footprint.mean_input,
                    "output_tokens": volume
                    * repeats
                    * (cap if completion == "cap" else footprint.mean_output),
                }
                by_kind.setdefault(kind, []).append(entries[kind])
            per_arm[arm][stage] = {**totals(entries.values()), "by_kind": entries}
    stages = {
        stage: totals(arm[stage] for arm in per_arm.values())
        for stage in ("search", "application")
    }
    return {
        "protocol": name,
        "sizes": {"train": train, "validation": val, "application": test},
        "steps": steps,
        "repeats": repeats,
        "candidate_source": candidate_source,
        "candidates_per_document": candidates,
        "accepted_per_gepa": accepted,
        "completion": completion,
        **totals(stages.values()),
        "stages": stages,
        "by_kind": {kind: totals(rows) for kind, rows in by_kind.items()},
        "per_arm": per_arm,
    }


def _route_prices(projection, routes):
    rows = []
    for route in routes:
        rates = [
            money(route["input_usd_per_million"]),
            money(route["output_usd_per_million"]),
        ]
        amount = price(
            str(projection["input_tokens"]), str(projection["output_tokens"]), rates
        )
        rows.append(
            {
                "model": route["model"],
                "provider": route.get("provider"),
                "tag": route.get("tag"),
                "usd": str(amount.quantize(money("0.000001"))),
            }
        )
    return rows


def cost_graph_pilot(documents, task, tokenize, routes, message_overhead=0):
    """1/1/1 train-only, one accepted proposal per arm, changed graphs applied.

    Size the native requests, without ranking or executing model answers.
    Gold is used solely as an answer-length proxy. Each offered candidate
    gets a separate question in the structural child and during application.
    """
    from .aflow import ProposalContext, Round
    from .graph_pilot import request
    from .rehearsal import ALLOWED, pipeline, scripted_proposal

    if task not in ("ner", "re"):
        raise ValueError("Unexpected task")
    docs = [d for d in documents if task == "ner" or d["re_ok"]][:3]
    if len({d["id"] for d in docs}) != 3:
        raise ValueError("Three distinct train documents required")
    entries = []

    def record(kind, messages, response):
        inputs = sum(tokenize(m["content"]) + message_overhead for m in messages)
        entries.append(
            {"kind": kind, "input_tokens": inputs, "output_tokens": tokenize(response)}
        )

    direct = base(task)
    verified = base(task, verified=True)
    first = None
    for i, d in enumerate(docs):
        view = public(d, task)
        expected = gold(d, task)
        raw = json.dumps({"items": expected}, ensure_ascii=False, separators=(",", ":"))
        candidates, invalid = parse(raw, view, task, direct["format"])
        # Two parent and two child extractions. Only the two chosen graphs
        # reach the held-out train document used for application.
        for _ in range(4 if i < 2 else 2):
            record("extract", prompt(view, task, direct), raw)
        for item in candidates:
            record("verify", question(task, view, item, verified["verifier"]), YES)
        if i == 0:
            first = {
                "public": view,
                "expected": expected,
                "trajectory": {
                    "raw": raw,
                    "initial": candidates,
                    "output": candidates,
                    "invalid": invalid,
                    "checks": [],
                    "score": score(expected, candidates, invalid),
                },
            }
    parent = Round(1, pipeline(task, False), None, None, 1.0, 0.0, ())
    for fixed in [True, False]:
        ctx = ProposalContext(parent, (), (), (first,), ALLOWED, fixed)
        example = scripted_proposal(task, ctx)
        answer = json.dumps(
            {
                "modification": example.modification,
                "workflow": example.workflow.to_dict(),
            },
            ensure_ascii=False,
        )
        record("graph", request(task, ctx), answer)
    total = {
        "calls": len(entries),
        "calls_by_kind": dict(Counter(row["kind"] for row in entries)),
        "input_tokens": sum(e["input_tokens"] for e in entries),
        "output_tokens": sum(e["output_tokens"] for e in entries),
    }
    return {**total, "prices": _route_prices(total, routes)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.json"))
    parser.add_argument(
        "--graph-pilot",
        action="store_true",
        help="Also size the 1/1/1 AFlow pilot from the first eligible train documents",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--rates-file", type=Path)
    source.add_argument("--rates", nargs=2, metavar=("INPUT", "OUTPUT"))
    parser.add_argument("--candidates", type=int, nargs="*", default=[1])
    parser.add_argument(
        "--message-overhead", type=int, default=0, help="assumed tokens per API message"
    )
    parser.add_argument(
        "--ouroboros-repo",
        type=Path,
        help="measure added host context with the closed-loop fixture",
    )
    args = parser.parse_args(argv)
    if args.train.name.lower() != "train.json":
        parser.error("--train must name a prepared train.json file")
    # Refuse the known protected files even when train.json is a link to one of them.
    if args.train.resolve().name.lower() != "train.json":
        parser.error("--train resolves to a file other than train.json")
    import tiktoken

    encoder = tiktoken.get_encoding("o200k_base")

    def tokenize(value):
        return len(encoder.encode_ordinary(value))

    extra = (
        ouroboros_overhead(args.ouroboros_repo, tokenize, args.message_overhead)
        if args.ouroboros_repo
        else 0
    )
    documents = json.loads(args.train.read_text(encoding="utf-8"))
    result = {
        "tokenizer": "tiktoken o200k_base (proxy)",
        "message_overhead": args.message_overhead,
        "ouroboros_overhead": extra,
        "tariff_date": None,
        "tasks": {},
    }
    routes = []
    if args.rates_file:
        tariffs = json.loads(args.rates_file.read_text(encoding="utf-8"))
        result["tariff_date"], routes = tariffs.get("date"), tariffs["routes"]
    elif args.rates:
        routes = [
            dict(
                zip(
                    ("input_usd_per_million", "output_usd_per_million"),
                    args.rates,
                    strict=True,
                ),
                model="custom",
            )
        ]
    for task in ("ner", "re"):
        profile = measure_train(
            documents,
            task,
            tokenize,
            message_overhead=args.message_overhead,
            ouro_overhead=extra,
        )
        projections = []
        for protocol in PROTOCOLS:
            for candidates in (None, *dict.fromkeys(args.candidates)):
                for accepted in (0, protocol[4]):
                    for completion in ("proxy", "cap"):
                        item = project(
                            profile,
                            protocol,
                            candidates=candidates,
                            accepted=accepted,
                            completion=completion,
                        )
                        item["prices"] = _route_prices(item, routes)
                        projections.append(item)
        result["tasks"][task] = {
            **profile,
            "footprints": {
                key: vars(value) for key, value in profile["footprints"].items()
            },
            "projections": projections,
        }
        if args.graph_pilot:
            result["tasks"][task]["graph_pilot"] = cost_graph_pilot(
                documents, task, tokenize, routes, args.message_overhead
            )
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
