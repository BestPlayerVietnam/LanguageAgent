"""Fail closed on incomplete model/seed cells, leaked IDs or inconsistent scores."""

import argparse
import json
from collections import Counter
from math import isclose
from pathlib import Path

from .corpus import digest, read
from .evidence import fingerprint
from .term_format import SPAN_OPS, decode_spans
from .term_mutators import SELF, TEACHER, cells, check_roles, identities
from .terms import ARMS, FIXED, LAB_ARMS, OURS


def check(condition, message):
    if not condition:
        raise ValueError(message)


def recount(doc, row):
    """Independent multiset scorer from raw JSON, including invalid items."""
    try:
        response = json.loads(row["raw"])
        if (
            not isinstance(response, dict)
            or set(response) != {"items"}
            or not isinstance(response["items"], list)
        ):
            raise ValueError
        items = response["items"]
        invalid = 0
    except (ValueError, TypeError):
        items = []
        invalid = 1
    valid = []
    for item in items:
        if (
            isinstance(item, list)
            and len(item) == 2
            and all(type(x) is int for x in item)
            and 0 <= item[0] < item[1] <= len(doc["tokens"])
        ):
            valid.append(item)
        else:
            invalid += 1
    check(
        row["id"] == doc["id"] and valid == row["output"] and invalid == row["invalid"],
        "Invalid parsed prediction",
    )
    truth = Counter(map(tuple, doc["terms"]))
    check(truth == Counter(map(tuple, row["reference"])), "Reference mismatch")
    unmatched = list(map(tuple, valid))
    hits = 0
    for mention in truth.elements():
        if mention in unmatched:
            unmatched.remove(mention)
            hits += 1
    counts = (hits, len(unmatched) + invalid, truth.total() - hits)
    check(
        counts == tuple(row["score"][k] for k in ("tp", "fp", "fn")),
        "Incorrect counters",
    )
    return counts


def check_scores(cells, docs, report, lab=False):
    arms = LAB_ARMS if lab else ARMS
    for (role, seed), (selected, records) in cells.items():
        check(set(records) == set(arms), "Incomplete application")
        scores = report["runs"][f"{role}-{seed}"]["scores"]
        for arm, rows in records.items():
            totals = [recount(doc, row) for doc, row in zip(docs, rows, strict=True)]
            tp, fp, fn = map(sum, zip(*totals, strict=True))
            actual = scores[arm]
            check(
                (tp, fp, fn) == tuple(actual[k] for k in ("tp", "fp", "fn")),
                "Invalid aggregate",
            )
            check(
                isclose(actual["f1"], tp / (tp + 0.5 * (fp + fn))), "Invalid micro-F1"
            )
        if not lab:
            for arm in (OURS, FIXED):
                check(
                    len({r["policy"] for r in records[arm]}) == 1, "Unfrozen topology"
                )
    return len(cells) * len(arms) * len(docs)


def validate_events(protocol, stage, events, extra, *, before_send=False):
    for event in events:
        phase, uid, kind = event["phase"], event["uid"], event["kind"]
        if kind in ("reflect", "graph_fixed", "graph_structural"):
            check(
                phase == "train" and stage == ("fit" if kind == "reflect" else "aflow"),
                "Optimization outside train",
            )
        elif stage == "apply":
            check(
                phase == "test" and uid in [*protocol["application"], *extra],
                "Invalid application document",
            )
        elif stage == "validate":
            check(
                phase == "val" and uid in protocol["validation"],
                "Invalid validation document",
            )
        elif phase == "train":
            check(uid in protocol["train"], "Non-training trace")
        else:
            field = "gepa_validation" if stage == "fit" else "validation"
            check(phase == "val" and uid in protocol[field], "Wrong tuning partition")
        if not before_send and not protocol["fixture"]:
            check(event["response"]["finish_reason"] == "stop", "Incomplete answer")
            if (
                protocol.get("protocol") in ("paired-terms-v6", "paired-terms-v7")
                and kind in SPAN_OPS
            ):
                wire = event["response"].get("wire_content")
                check(
                    isinstance(wire, str) and decode_spans(wire) == event["raw"],
                    "Model response and decoded spans disagree",
                )


def verify_execution(folder, attempt, protocol, lock, ledger, extra):
    schedule = cells(protocol)
    paired = protocol["protocol"] in (
        "paired-terms-v4",
        "paired-terms-v5",
        "paired-terms-v6",
        "paired-terms-v7",
    )
    if protocol["protocol"] == "paired-terms-v7":
        check(
            protocol.get("decoding") == {"temperature": 0, "frequency_penalty": 0.1},
            "Wrong decoding contract",
        )
    check(not paired or TEACHER in protocol["config"], "Missing teacher")
    check(
        set(lock["programs"]) == set(ledger) == set(schedule),
        "Missing model, seed or series",
    )
    check(lock["protocol_sha256"] == fingerprint(protocol), "Protocol changed")
    for key, stages in ledger.items():
        frozen = lock["programs"][key]
        role, _, series = schedule[key]
        identity = identities(protocol["config"], role, series)
        if paired:
            check(frozen["models"] == identity, "Changed proposer or target")
        check(set(stages) == {"fit", "aflow", "validate", "apply"}, "Missing stage")
        for stage, receipt in stages.items():
            if stage != "apply":
                check(
                    receipt == frozen["receipts"][stage], "Changed development receipt"
                )
            root = folder / "ledger" / key / stage
            rows = [
                json.loads(x)
                for x in (root / "messages.jsonl")
                .read_text(encoding="utf8")
                .splitlines()
            ]
            check(
                receipt
                == read(root / "completed.json")
                == {"responses": len(rows), "journal": fingerprint(rows)}
                and not (root / "pending.json").exists(),
                "Invalid or pending response journal",
            )
            validate_events(protocol, stage, rows, extra if series == SELF else ())
            if paired:
                check_roles(protocol, identity, stage, rows)
        for arm in (FIXED, OURS):
            history = read(attempt / key / "development" / (arm + ".json"))
            plan = frozen["aflow"][arm]
            check(
                fingerprint(history) == plan["history_sha256"], "AFlow history changed"
            )
            best = max(history["rounds"], key=lambda r: r["score"])
            check(
                best["id"] == plan["round"] == history["best_round"]
                and best["score"] == plan["validation_mean_f1"],
                "Invalid AFlow selection",
            )
            if not protocol["fixture"]:
                path = attempt / key / "application" / "predictions.jsonl"
                for line in path.read_text(encoding="utf8").splitlines():
                    row = json.loads(line)
                    if row["arm"] == arm:
                        check(
                            row["policy"] == plan["policy"], "Different graph on test"
                        )


def seal(attempt):
    return {
        p.relative_to(attempt).as_posix(): digest(p.read_bytes())
        for p in sorted(attempt.rglob("*"))
        if p.is_file()
    }


def verify(folder):
    complete = read(folder / "complete.json")
    attempt = folder / complete["directory"]
    check(attempt.resolve().parent == folder.resolve(), "Invalid attempt path")
    protocol = read(folder / "protocol.json")
    lock = read(folder / "frozen.json")
    check(complete["frozen_sha256"] == fingerprint(lock), "Frozen programs changed")
    check(complete["files"] == seal(attempt), "Changed output file")
    audit = read(attempt / "audit.json")
    check(
        complete["status"]
        == (
            "fixture_only"
            if protocol["fixture"]
            else "train_calibration"
            if protocol["pilot"]
            else "held_out"
        ),
        "Status mismatch",
    )
    verify_execution(
        folder,
        attempt,
        protocol,
        lock,
        read(attempt / "execution.json"),
        audit["transfer_ids"],
    )
    return {
        "status": complete["status"],
        "verified_cells": len(lock["programs"]),
        "rescored_predictions": audit["rescored_predictions"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(verify(parser.parse_args().run)))
