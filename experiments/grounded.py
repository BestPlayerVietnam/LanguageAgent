"""Train-only paired comparison of two output encodings and four execution graphs."""

import argparse
import json
import os
import re
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

from experiments.roles.actors import native_request
from experiments.roles.program import Program
from experiments.roles.transport import require
from experiments.tagged.codec import encode, pattern, render, tag_body
from experiments.tagged.probe import routes
from experiments.tagged.sequence import STRING_TASK, decode_string, single_string
from experiments.tagged.study import SETTINGS, verify, verify_lock
from experiments.tagged.team import GRAPHS, Team
from experiments.tagged.wire import Journal, checked
from languageagent.corpus import digest, read, save, split
from languageagent.engine import load_loop
from languageagent.evidence import fingerprint
from languageagent.task import public
from languageagent.term_audit import seal
from languageagent.term_experiment import (
    ROOT,
    disjoint,
    exclusive,
    locked_json,
    observer,
)
from languageagent.terms import SOURCE

FORMATS = ("index", "word")
SHAPES = ("direct", *GRAPHS)
WORD_TASK = STRING_TASK.replace(
    "Для каждого номера поставь одну метку.",
    "После каждого токена поставь одну метку.",
).replace(
    "В строке стоят чередующиеся номера и метки, разделённые одним пробелом.",
    "В строке стоят чередующиеся исходные токены без номеров и метки, разделённые одним пробелом.",
)
require(
    "после каждого токена" in WORD_TASK.lower() and "без номеров" in WORD_TASK,
    "Stale instructions",
)


@lru_cache(maxsize=128)
def word_pattern(tokens):
    """Exact literals in the decoded JSON string, including repeated tokens."""
    require(
        tokens
        and all(
            type(t) is str and t and t.isprintable() and not any(c.isspace() for c in t)
            for t in tokens
        ),
        "Expected visible tokens",
    )

    def literal(t):
        return "".join(("\\" if c in r"\.^$|()[]{}*+?" else "") + c for c in t)

    return (
        "^"
        + " ".join(
            literal(t) + (" [BIO]" if i else " [BO]") for i, t in enumerate(tokens)
        )
        + "$"
    )


def decode_words(raw, tokens):
    value = json.loads(raw)
    require(
        type(value) is str and re.fullmatch(word_pattern(tokens), value) is not None,
        "Invalid copied sequence",
    )
    fields = value.split(" ")
    require(tuple(fields[::2]) == tokens, "Token alignment changed")
    numbered = " ".join(f"{i} {t}" for i, t in enumerate(fields[1::2], 1))
    return decode_string(json.dumps(numbered), len(tokens))


def read_pairs(raw, tokens):
    """Measure exact compliance separately from lossless separation of fixed pairs."""
    value = json.loads(raw)
    require(type(value) is str, "Expected a single JSON string")
    if re.fullmatch(word_pattern(tokens), value):
        return decode_words(raw, tokens), True
    i = 0
    numbered = []
    for j, word in enumerate(tokens, 1):
        if j > 1 and value[i : i + 1] == " ":
            i += 1
        require(value.startswith(word + " ", i), "Changed token or separator")
        i += len(word) + 1
        require(
            i < len(value) and value[i] in ("BO" if j == 1 else "BIO"),
            "Expected exactly one label",
        )
        numbered.append(f"{j} {value[i]}")
        i += 1
    require(i == len(value), "Trailing output")
    return decode_string(json.dumps(" ".join(numbered)), len(tokens)), False


class PairedJournal(Journal):
    spacing = False

    def tag(self, event, messages, n, *, raw=False, task_id=None):
        fmt, shape = event["arm"].split("/")
        require(fmt in FORMATS and shape in SHAPES, "Unknown condition")
        tokens = self.tokens[event["uid"]]
        require(len(tokens) == n, "Different document")
        messages = single_string(messages)
        if fmt == "word":
            s = messages[0]["content"]
            require(s.count(STRING_TASK) == 1, "Wrong task")
            messages[0]["content"] = s.replace(STRING_TASK, WORD_TASK)
        answer = {}

        def send(actual):
            clean = actual if raw else native_request(messages, actual)
            body = tag_body(self.route, clean, n, self.seed)
            regex = word_pattern(tokens) if fmt == "word" else pattern(n)
            body["response_format"]["json_schema"] = {
                "name": "sequence",
                "strict": True,
                "schema": {"type": "string", "pattern": regex},
            }
            shared = shape in ("specialists", "cascade") and event["slot"] == "first"
            row = {**event, "arm": fmt + "/shared"} if shared else event
            if shared and shape == "cascade":
                key = fingerprint(row)
                require(key in self.used, "Expected an earlier specialist")
                saved = read(self.root / "events" / self.key / (key + ".json"))
                text = checked(saved, self.mode, row, body)
            else:
                dummy = (
                    " ".join(f"{t} O" for t in tokens)
                    if fmt == "word"
                    else encode(n, [])
                )
                text, key = self.request(row, body, json.dumps(dummy))
            spans, strict = (
                read_pairs(text, tokens)
                if fmt == "word" and self.spacing
                else (
                    decode_words(text, tokens)
                    if fmt == "word"
                    else decode_string(text, n),
                    True,
                )
            )
            answer.update(event=key, output=spans, strict=strict)
            return text, {}

        if raw:
            send(messages)
        else:
            self.loop(deepcopy(messages), send, self.route["model"], task_id=task_id)
        require(answer, "Empty turn")
        return answer


def record(job):
    folder, p, key, views, hints, readonly = job
    api = PairedJournal(
        folder, p, key, load_loop(ROOT / "modules/ouroboros"), readonly=readonly
    )
    api.spacing = p["spacing_analysis"]
    api.tokens = {v["id"]: tuple(v["tokens"]) for v in views}
    team = Team(api, hints)
    instruction = p["instructions"][key]

    def document(pair):
        i, v = pair
        rows = []
        for fmt in FORMATS if i % 2 == 0 else FORMATS[::-1]:
            # Always measure the shared first turn before reusing it.
            for shape in SHAPES:
                arm = fmt + "/" + shape
                if shape == "direct":
                    event = {
                        "arm": arm,
                        "phase": "application",
                        "uid": v["id"],
                        "slot": "only",
                    }
                    step = api.tag(
                        event,
                        render(v, instruction=instruction),
                        len(v["tokens"]),
                        raw=True,
                    )
                    steps = [step]
                else:
                    program = Program(shape, "off", instruction)
                    result = team.run(program, v, "application", arm)
                    steps = result["decisions"]
                rows.append(
                    {
                        "id": v["id"],
                        "arm": arm,
                        "model": key,
                        "events": [step["event"] for step in steps],
                        "strict": [step["strict"] for step in steps],
                        "prediction": [list(span) for span in steps[-1]["output"]],
                    }
                )
        return rows

    with ThreadPoolExecutor(max_workers=p["workers"]) as pool:
        rows = [r for group in pool.map(document, enumerate(views)) for r in group]
    files = {f.stem for f in (folder / "events" / key).glob("*.json")}
    require(
        api.used == files and len(files) == 18 * len(views),
        "Incomplete or extra events",
    )
    return rows


def strict_metrics(gold, out, flags):
    """Strict pipeline abstains on failure at any step. Also expose valid-only counts."""
    require(
        len(flags) in (1, 3) and all(type(flag) is bool for flag in flags),
        "Missing step status",
    )
    valid = all(flags)
    delivered = out if valid else Counter()
    hits = (gold & delivered).total()
    return Counter(
        documents=1,
        valid=int(valid),
        invalid=int(not valid),
        invalid_final=int(not flags[-1]),
        attributed_to_failure=0 if valid else gold.total(),
        tp=hits,
        fp=delivered.total() - hits,
        fn=gold.total() - hits,
    )


def summarize(folder, p, docs, rows):
    lookup = {d["id"]: d for d in docs}
    expected = {
        (k, f + "/" + a, u)
        for k in p["instructions"]
        for f in FORMATS
        for a in SHAPES
        for u in lookup
    }
    usage = {}
    ids = set()
    for f in (folder / "events").glob("*/*.json"):
        response = read(f)["response"]
        if p["mode"] == "paid":
            require(response["id"] not in ids, "Duplicate provider ID")
            ids.add(response["id"])
        usage[f.parent.name, f.stem] = response.get("tokens", {})
    counts = {}
    strict = {}
    for row in rows:
        k, a, u = row["model"], row["arm"], row["id"]
        expected.remove((k, a, u))
        gold = Counter(map(tuple, lookup[u]["terms"]))
        out = Counter(map(tuple, row["prediction"]))
        pipeline = strict_metrics(gold, out, row["strict"])
        strict.setdefault(k, {}).setdefault(a, Counter()).update(pipeline)
        row["pipeline"] = dict(pipeline)
        hits = (gold & out).total()
        nums = Counter(
            tp=hits,
            fp=out.total() - hits,
            fn=gold.total() - hits,
            calls=len(row["events"]),
            decisions=len(row["events"]) * len(lookup[u]["tokens"]),
        )
        for event in row["events"]:
            nums.update(usage[k, event])
        row["counts"] = dict(nums)
        counts.setdefault(k, {}).setdefault(a, Counter()).update(nums)
    require(not expected, "Missing predictions")
    for model in counts.values():
        for v in model.values():
            den = 2 * v["tp"] + v["fp"] + v["fn"]
            v["micro_f1"] = 2 * v["tp"] / den if den else None
    for model in strict.values():
        for v in model.values():
            den = 2 * v["tp"] + v["fp"] + v["fn"]
            v["micro_f1"] = 2 * v["tp"] / den if den else None
            valid_den = den - v["attributed_to_failure"]
            v["valid_only_f1"] = 2 * v["tp"] / valid_den if valid_den else None
    return {"scores": counts, "strict_pipeline": strict, "documents": rows}


def study(parent, folder, cli, mode, *, resume=False, readonly=False, inherited=None):
    cfg, base, lock = (
        read(SETTINGS),
        read(parent / "protocol.json"),
        read(parent / "frozen.json"),
    )
    require(
        mode == base["mode"] and base["no_holdout"] and cfg == base["settings"],
        "Wrong parent",
    )
    verify(parent, cli)
    verify_lock(parent, base, lock)
    start = sum(cfg[k] for k in ("skip", "fit", "inner", "validation", "application"))
    train = split(ROOT / "data", "train", "ner")
    docs = train[start : start + 8]
    require(start == 48 and len(docs) == 8, "Wrong training slice")
    disjoint(train[:start], docs)
    views = [public(d, "ner") for d in docs]
    for v in views:
        word_pattern(tuple(v["tokens"]))
    tool = observer(cli)
    hints = {v["id"]: tool(SOURCE, v)["phrases"] for v in views}
    p = {
        "name": "grounded-v1",
        "mode": mode,
        "settings": cfg,
        "routes": base["routes"],
        "no_holdout": True,
        "train_range": [start, start + len(docs)],
        "parent": fingerprint(read(parent / "complete.json")),
        "source": digest(Path(__file__).read_bytes()),
        "workers": 4,
        "inputs": fingerprint(views),
        "hints": fingerprint(hints),
        "instructions": {
            k: lock["models"][k]["programs"]["gepa"] for k in cfg["targets"]
        },
        "formats": list(FORMATS),
        "shapes": list(SHAPES),
        "primary": ["gemma4", "word/replicas", "index/replicas", "exact_micro_f1"],
    }
    if inherited is not None:
        require(
            not (inherited / "active.lock").exists()
            and not list(inherited.glob("events/*/pending/*.json")),
            "Unresolved original run",
        )
        old_protocol = read(inherited / "protocol.json")
        require(
            old_protocol
            in (
                {**p, "source": old_protocol["source"]},
                {
                    **p,
                    "name": "grounded-v2",
                    "source": old_protocol["source"],
                    "spacing_analysis": False,
                },
            ),
            "Mismatched original settings",
        )
        prior = seal(inherited / "events")
        require(
            prior
            and all(len(Path(f).parts) == 2 and f.endswith(".json") for f in prior),
            "Wrong event path",
        )
        p.update(original=fingerprint(old_protocol), inherited=prior)
    p.update(name="grounded-v2", spacing_analysis=inherited is not None)
    if not readonly:
        require(routes(mode, cfg) == p["routes"], "Changed routes")

    def launch():
        if readonly:
            old = read(folder / "complete.json")
            require(
                old["events"] == seal(folder / "events")
                and read(folder / "protocol.json") == p,
                "Changed evidence",
            )
        else:
            locked_json(folder / "protocol.json", p)
        require(
            not list(folder.glob("events/*/pending/*.json")),
            "Check transport before resuming",
        )
        if inherited is not None:
            for filename, expected in p["inherited"].items():
                target = folder / "events" / filename
                if not readonly and not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(inherited / "events" / filename, target)
                require(
                    digest(target.read_bytes()) == expected, "Changed original response"
                )
        jobs = [(folder, p, k, views, hints, readonly) for k in cfg["targets"]]
        with ProcessPoolExecutor(
            max_workers=len(jobs), mp_context=get_context("spawn")
        ) as pool:
            rows = [r for group in pool.map(record, jobs) for r in group]
        require(len(rows) == len(views) * len(jobs) * 8, "Incomplete matrix")
        receipt = {
            "status": "fixture_only" if mode == "fixture" else "train_calibration",
            "protocol": fingerprint(p),
            "events": seal(folder / "events"),
            "physical": len(views) * len(jobs) * 18,
            "spacing_only": sorted(
                {
                    r["model"] + "/" + key
                    for r in rows
                    for key, strict in zip(r["events"], r["strict"], strict=True)
                    if not strict
                }
            ),
            "logical": sum(len(r["events"]) for r in rows),
        }
        if mode != "fixture":
            table = summarize(folder, p, docs, rows)
            receipt["scores"] = fingerprint(table)
            if readonly:
                require(read(folder / "scores.json") == table, "Changed scores")
            else:
                save(folder / "scores.json", table)
        if readonly:
            require(old == receipt, "Wrong receipt")
        else:
            save(folder / "complete.json", receipt)
        print(
            "Paired",
            receipt["status"],
            receipt["physical"],
            receipt["logical"],
            flush=True,
        )

    if readonly:
        launch()
    else:
        with exclusive(folder, resume):
            launch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paid", action="store_true")
    mode.add_argument("--local", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--from-strict",
        type=Path,
        help="Supplement using the complete available original evidence, accepting omitted spaces between fixed pairs",
    )
    args = parser.parse_args()
    if args.verify and args.resume:
        parser.error("Replay cannot resume a run")
    transport = (
        read(args.run / "protocol.json")["mode"]
        if args.verify
        else "paid"
        if args.paid
        else "local"
        if args.local
        else "fixture"
    )
    study(
        args.parent,
        args.run,
        Path(os.environ["LANGUAGEAGENT_KLAN"]),
        transport,
        resume=args.resume,
        readonly=args.verify,
        inherited=args.from_strict,
    )
