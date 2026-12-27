"""Descriptive diagnostics for a completed study. No rescoring or new generations."""

import argparse
import json
from collections import Counter
from pathlib import Path

from experiments.roles.audit import verify
from experiments.roles.run import partitions
from languageagent.corpus import read
from languageagent.task import document_f1


def copy_status(raw, tokens, invalid, output):
    if not invalid:
        return "valid_marked" if output else "valid_empty"
    unmarked = raw.replace("@@", "").replace("##", "")
    if unmarked.split() == tokens:
        return "same_tokens_invalid_markup"
    if "".join(unmarked.split()) == "".join(tokens):
        return "same_characters_different_tokenization"
    return "different_characters"


def observations(doc, row):
    gold = Counter(map(tuple, doc["terms"]))
    final = Counter(map(tuple, row["output"]))
    hits = gold & final
    nums = Counter(
        gold=gold.total(), tp=hits.total(), final_invalid=int(row["invalid"] > 0)
    )
    catalog = set(map(tuple, row["klan"]["phrases"])) if row["klan"] else set()
    if row["klan"] is not None:
        matched = gold & Counter(catalog)
        nums.update(
            catalog_candidates=len(catalog),
            catalog_covered=matched.total(),
            tp_inside_catalog=(hits & matched).total(),
            tp_outside_catalog=(hits - matched).total(),
        )
    calls = row["decisions"]
    for c in calls:
        if c["kind"] == "mark":
            nums[copy_status(c["raw"], doc["tokens"], c["invalid"], c["output"])] += 1
    if len(calls) == 3:
        pool = Counter(map(tuple, calls[-1]["candidates"]))
        available = gold & pool
        a, b = (set(map(tuple, s["output"])) for s in calls[:2])
        nums.update(
            same_worker_outputs=int(a == b),
            both_workers_valid=int(not calls[0]["invalid"] and not calls[1]["invalid"]),
            available=available.total(),
            missed_by_verifier=(available - hits).total(),
            absent_from_pool=(gold - available).total(),
            tp_catalog_only=(hits & Counter(catalog - a - b)).total(),
            tp_from_first=(hits & Counter(a)).total(),
            tp_from_second=(hits & Counter(b)).total(),
        )
    return nums


def describe(root):
    proof = verify(root)
    if proof["status"] != "train_calibration":
        raise ValueError("Real, completed calibration required")
    cfg = read(root / "protocol.json")["settings"]
    docs = {d["id"]: d for d in partitions(cfg)["application"]}
    folder = root / read(root / "complete.json")["directory"]
    result = {}
    for key in cfg["models"]:
        rows = read(folder / key / "predictions.json")
        by_arm = {}
        per_doc = {}
        for row in rows:
            arm = row["arm"]
            by_arm.setdefault(arm, Counter()).update(observations(docs[row["id"]], row))
            per_doc.setdefault(arm, {})[row["id"]] = document_f1(row)
        differences = {}
        for a, b in [
            ("mark_skills", "mark"),
            ("specialists_skills", "specialists"),
            ("specialists", "replicas"),
            ("replicas", "single_review"),
            ("ours", "fixed"),
            ("ours", "ouroboros"),
        ]:
            tally = Counter()
            for uid in docs:
                x, y = per_doc[a][uid], per_doc[b][uid]
                tally["win" if x > y else "loss" if x < y else "tie"] += 1
            differences[a + "-" + b] = dict(tally)
        result[key] = {"counts": by_arm, "document_comparisons": differences}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(describe(parser.parse_args().root), indent=2))
