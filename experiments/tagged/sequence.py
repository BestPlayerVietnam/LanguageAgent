"""Strict transport. A single constrained JSON string with no free field separators."""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
from uuid import uuid4

from experiments.roles.actors import native_request
from experiments.roles.transport import require
from languageagent.corpus import digest, read, save
from languageagent.engine import load_loop
from languageagent.evidence import fingerprint
from languageagent.term_audit import seal
from languageagent.term_experiment import ROOT, exclusive, locked_json

from .codec import TASK, decode, encode, pattern, render, tag_body
from .probe import ARMS, CONF, inputs, routes, sources, summarize
from .wire import Journal

NAME = "indexed-iob-string-v2"
STRING_TASK = TASK.replace(
    "В поле tags для каждого номера", "Для каждого номера"
).replace(
    "Верни только JSON. В tags стоят",
    "Верни одну строку JSON в кавычках, без полей объекта. В строке стоят",
)
require(
    "tags" not in STRING_TASK and STRING_TASK != TASK, "Schema instructions changed"
)


def single_string(messages):
    result = deepcopy(messages)
    first = result[0]
    require(
        first["role"] == "system" and first["content"].count(TASK) == 1,
        "Missing tagging instruction",
    )
    first["content"] = first["content"].replace(TASK, STRING_TASK)
    return result


def decode_string(raw, n):
    # Reuse the exact same slot decoder. No extraction of substrings or alternate envelopes.
    value = json.loads(raw)
    require(type(value) is str, "Expected exactly one JSON string")
    return decode(json.dumps({"tags": value}), n)


class SequenceJournal(Journal):
    def tag(self, event, messages, n, *, raw=False, task_id=None):
        messages = single_string(messages)
        answer = {}

        def send(actual):
            clean = actual if raw else native_request(messages, actual)
            body = tag_body(self.route, clean, n, self.seed)
            body["response_format"]["json_schema"] = {
                "name": "sequence",
                "strict": True,
                "schema": {"type": "string", "pattern": pattern(n)},
            }
            text, key = self.request(event, body, json.dumps(encode(n, [])))
            answer.update(event=key, output=decode_string(text, n))
            return text, {}

        if raw:
            send(messages)
        else:
            self.loop(
                deepcopy(messages),
                send,
                self.route["model"],
                task_id=task_id or fingerprint(event)[:24],
            )
        return answer


def evidence(cli):
    out = sources(cli)
    src = Path(__file__).resolve()
    out["code"][src.relative_to(ROOT).as_posix()] = digest(src.read_bytes())
    return out


def target(job):
    root, p, key, views, hints, replay = job
    api = SequenceJournal(
        root, p, key, load_loop(ROOT / "modules/ouroboros"), readonly=replay
    )

    def document(pair):
        i, v = pair
        j = i % len(ARMS)
        results = []
        for arm in ARMS[j:] + ARMS[:j]:
            e = {"uid": v["id"], "arm": arm, "phase": "application", "slot": "only"}
            msgs = render(
                v,
                hints=hints[v["id"]] if arm in ("klan", "masked") else None,
                masked=arm == "masked",
            )
            results.append(
                {**e, **api.tag(e, msgs, len(v["tokens"]), raw=arm == "llm")}
            )
        if not replay:
            print(key, "complete document", i + 1, flush=True)
        return results

    with ThreadPoolExecutor(max_workers=p["parallel_documents"]) as workers:
        rows = [r for group in workers.map(document, enumerate(views)) for r in group]
    require(
        len(api.used) == len(rows)
        and api.used == {f.stem for f in (root / "events" / key).glob("*.json")},
        "Unexpected receipts",
    )
    return rows


def study(root, mode, cli, resume=False, verify=False):
    cfg = {**read(CONF), "name": NAME}
    docs, views, hints = inputs(cfg, cli)
    keys = cfg["targets"]
    ref = read(root / "protocol.json") if verify else None
    if verify:
        mode = ref["mode"]
    p = {
        "settings": cfg,
        "mode": mode,
        "no_holdout": True,
        "sources": evidence(cli),
        "routes": ref["routes"] if verify else routes(mode, cfg),
        "ids": [v["id"] for v in views],
        "input": fingerprint([views, hints]),
        "parallel_documents": 2,
    }
    print("Sequence", root, mode, flush=True)
    if verify:
        require(ref == p, "Source or data drift")
        old = read(root / "complete.json")
        require(
            old["protocol"] == fingerprint(p)
            and old["events"] == seal(root / "events")
            and old["files"] == seal(root / "results"),
            "Inconsistent files",
        )
    else:
        locked_json(root / "protocol.json", p)
    require(not list(root.glob("events/*/pending/*.json")), "Check unresolved requests")
    with ProcessPoolExecutor(
        max_workers=len(keys), mp_context=get_context("spawn")
    ) as pool:
        rows = dict(
            zip(
                keys,
                pool.map(target, [(root, p, k, views, hints, verify) for k in keys]),
                strict=True,
            )
        )
    require(
        read(root / "protocol.json") == p and evidence(cli) == p["sources"], "Run drift"
    )
    scores, pairs, counts = summarize(root, p, rows, docs)
    require(counts["valid"] == len(keys) * len(ARMS) * len(views), "Incomplete matrix")
    folder = root / "results"
    status = "fixture_only" if mode == "fixture" else "train_calibration"
    if verify:
        require(old["audit"] == counts and old["status"] == status, "Recount disagrees")
        if mode != "fixture":
            require(
                read(folder / "scores.json") == scores
                and read(folder / "pairs.json") == pairs,
                "Changed metrics",
            )
    else:
        save(folder / "audit.json", counts)
        if mode != "fixture":
            save(folder / "scores.json", scores)
            save(folder / "pairs.json", pairs)
            with (folder / "scores.csv").open(
                "w", encoding="utf-8-sig", newline=""
            ) as f:
                writer = csv.DictWriter(f, fieldnames=list(scores[0]))
                writer.writeheader()
                writer.writerows(scores)
        save(
            root / "complete.json",
            {
                "status": status,
                "protocol": fingerprint(p),
                "events": seal(root / "events"),
                "files": seal(folder),
                "audit": counts,
            },
        )
    print("Complete", status, counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paid", action="store_true")
    mode.add_argument("--local", action="store_true")
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cli = Path(os.environ["LANGUAGEAGENT_KLAN"])
    if args.verify:
        study(args.verify, None, cli, verify=True)
    else:
        root = args.resume or ROOT / "runs" / ("sequence-" + uuid4().hex[:12])
        with exclusive(root, bool(args.resume)):
            study(
                root,
                "paid" if args.paid else "local" if args.local else "fixture",
                cli,
                bool(args.resume),
            )
