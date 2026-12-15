"""Paired document bootstrap of a micro-F1 difference from complete local runs."""

import argparse
import json
import math
import platform
from collections import Counter
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean, stdev

from .task import metrics

COUNTS = ("tp", "fp", "fn")


def document_counts(score):
    if not isinstance(score, dict) or any(
        type(score.get(name)) is not int or score[name] < 0 for name in COUNTS
    ):
        raise ValueError("TP, FP and FN must be nonnegative integers")
    return tuple(score[name] for name in COUNTS)


def identifier(value):
    return isinstance(value, str) and bool(value.strip())


def unique_names(values, label, *, allow_empty=False):
    if (
        not isinstance(values, list)
        or (not values and not allow_empty)
        or not all(identifier(value) for value in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"{label} requires unique nonempty string identifiers")
    return set(values)


def index_rows(rows):
    by_id = {}
    for row in rows:
        uid = row.get("id")
        if not identifier(uid) or uid in by_id:
            raise ValueError("Prediction rows require unique document identifiers")
        by_id[uid] = document_counts(row.get("score"))
    return by_id


def aggregate(counts):
    return metrics(*(sum(column) for column in zip(*counts, strict=True)))


def empirical_quantile(ordered, probability):
    # Inverse empirical CDF. Decimal avoids a floating-point jump in the rank.
    rank = max(1, math.ceil(probability * len(ordered)))
    return ordered[rank - 1]


def confidence_level(confidence):
    try:
        level = Decimal(str(confidence))
    except InvalidOperation:
        raise ValueError("Confidence must be between 0 and 1") from None
    if not level.is_finite() or not 0 < level < 1:
        raise ValueError("Confidence must be between 0 and 1")
    return level


def paired_bootstrap(
    left_rows, right_rows, *, replicates=10_000, seed=42, confidence="0.95"
):
    """Resample document pairs and recompute the ratio of summed counts for each arm."""
    if type(replicates) is not int or replicates < 1 or type(seed) is not int:
        raise ValueError("Use a positive integer replicate count and an integer seed")
    level = confidence_level(confidence)
    left, right = index_rows(left_rows), index_rows(right_rows)
    if not left or left.keys() != right.keys():
        raise ValueError(
            "Both arms must have the same nonempty set of document identifiers"
        )
    ids = sorted(left)
    pairs = [(left[uid], right[uid]) for uid in ids]
    for a, b in pairs:
        if a[0] + a[2] != b[0] + b[2]:
            raise ValueError("Arms disagree on a document's number of gold items")

    observed_left = aggregate(left.values())
    observed_right = aggregate(right.values())
    a, b = observed_left["f1"], observed_right["f1"]
    observed = a - b if a is not None and b is not None else None
    rng = Random(seed)
    undefined = {"left_only": 0, "right_only": 0, "both": 0}
    deltas = []
    for _ in range(replicates):
        # Sampling from the paired array guarantees that a duplicated index
        # contributes to both arms with the same multiplicity.
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        a_rows, b_rows = zip(*sample, strict=True)
        a, b = aggregate(a_rows)["f1"], aggregate(b_rows)["f1"]
        if a is None and b is None:
            undefined["both"] += 1
        elif a is None:
            undefined["left_only"] += 1
        elif b is None:
            undefined["right_only"] += 1
        else:
            deltas.append(a - b)
    interval = None
    if deltas:
        deltas.sort()
        tail = (1 - level) / 2
        interval = [
            empirical_quantile(deltas, tail),
            empirical_quantile(deltas, 1 - tail),
        ]
    excluded = sum(undefined.values())
    return {
        "documents": len(ids),
        "left_micro": observed_left,
        "right_micro": observed_right,
        "delta_micro_f1": observed,
        "confidence": str(level),
        "percentile_interval": interval,
        "interval_condition": "both_arms_defined",
        "replicates": replicates,
        "defined_replicates": len(deltas),
        "undefined_replicates": {"total": excluded, **undefined},
        "undefined_fraction": excluded / replicates,
        "bootstrap_seed": seed,
    }


class Journal:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.hashes = {}

    def content(self, name):
        raw = (self.folder / name).read_bytes()
        self.hashes[name] = sha256(raw).hexdigest()
        return raw.decode("utf-8-sig")

    def object(self, name):
        data = json.loads(self.content(name))
        if not isinstance(data, dict):
            raise TypeError(f"Expected an object in {name}")
        return data

    def entries(self, name):
        for index, line in enumerate(
            self.content(name).removesuffix("\n").split("\n"), 1
        ):
            try:
                row = json.loads(line)
            except ValueError:
                raise ValueError(f"Malformed JSON in {name}, line {index}") from None
            if not isinstance(row, dict):
                raise TypeError(f"Expected an object in {name}, line {index}")
            yield row


def check_usage(journal, rows, provider):
    expected = Counter()
    actual = Counter()
    for arm, answers in rows.items():
        for row in answers:
            expected[arm, row["id"], "extract"] = 1
            checks = row.get("checks")
            if not isinstance(checks, list):
                raise TypeError("Prediction lacks its verification log")
            if checks:
                expected[arm, row["id"], "verify"] = len(checks)
    for event in journal.entries("usage.jsonl"):
        if event.get("finish") == "length":
            raise ValueError("The run contains a truncated model response")
        if (
            event.get("model") != provider["model"]
            or event.get("provider") != provider["provider"]
        ):
            raise ValueError("Usage log differs from the run's model or provider")
        if event.get("phase") == "test":
            actual[event.get("arm"), event.get("uid"), event.get("kind")] += 1
    if actual != expected:
        raise ValueError(
            "Usage log does not cover every prediction and verification exactly once"
        )


def load_complete_run(folder):
    journal = Journal(folder)
    if (journal.folder / "incomplete.json").exists():
        raise ValueError("Run contains an incomplete marker")
    protocol = journal.object("protocol.json")
    summary = journal.object("summary.json")
    if (
        summary.get("status") != "complete"
        or protocol.get("fixture") is not False
        or protocol.get("pilot", False) is not False
        or protocol.get("application_source") != "test"
    ):
        raise ValueError(
            "Run must be complete, non-fixture and explicitly evaluated on test"
        )
    ids = unique_names(summary.get("ids"), "Test set")
    arms = unique_names(protocol.get("arms"), "Arms")
    train = unique_names(protocol.get("train"), "Train set", allow_empty=True)
    val = unique_names(protocol.get("validation"), "Validation set", allow_empty=True)
    if protocol.get("test_size") != len(ids) or ids & (train | val) or train & val:
        raise ValueError(
            "Evaluation identifiers conflict with the split in the protocol"
        )
    manifest = protocol.get("manifest")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("splits"), dict):
        raise TypeError("Protocol lacks the split manifest")
    for name, records in (("train", train), ("val", val), ("test", ids)):
        group = manifest["splits"].get(name)
        if not isinstance(group, dict) or not records <= unique_names(
            group.get("ids"), f"Manifest {name}", allow_empty=True
        ):
            raise ValueError(
                f"Run identifiers conflict with the manifest split: {name}"
            )
    for name in ("task", "seed"):
        if name not in protocol or protocol[name] != summary.get(name):
            raise ValueError(f"Protocol and summary disagree on {name}")
    if type(protocol["seed"]) is not int:
        raise ValueError("Missing search seed")
    provider = protocol.get("provider")
    if (
        not isinstance(provider, dict)
        or not all(
            identifier(provider.get(name)) for name in ("model", "tag", "provider")
        )
        or any(provider[name] != summary.get(name) for name in ("model", "tag"))
    ):
        raise ValueError("Protocol and summary disagree on the model route")
    frozen = journal.object("frozen.json")
    scores = summary.get("scores")
    if (
        frozen.keys() != arms
        or any(not isinstance(plan, dict) for plan in frozen.values())
        or not isinstance(scores, dict)
        or scores.keys() != arms
    ):
        raise ValueError("Frozen plans and summary must cover every declared arm")
    rows = {arm: [] for arm in protocol["arms"]}
    for row in journal.entries("predictions.jsonl"):
        if row.get("phase") == "test":
            arm = row.get("arm")
            if not identifier(arm) or arm not in rows or row.get("plan") != frozen[arm]:
                raise ValueError("Prediction does not reference a declared frozen plan")
            rows[arm].append(row)
    gold = None
    for arm, answers in rows.items():
        indexed = index_rows(answers)
        if indexed.keys() != ids:
            raise ValueError(f"Incomplete or unexpected test documents in arm {arm}")
        if document_counts(scores[arm]) != document_counts(aggregate(indexed.values())):
            raise ValueError(
                f"Summary scores do not match document counts in arm {arm}"
            )
        arm_gold = {uid: tp + fn for uid, (tp, _, fn) in indexed.items()}
        if gold is not None and arm_gold != gold:
            raise ValueError("Arms disagree on document gold totals")
        gold = arm_gold
    check_usage(journal, rows, provider)
    if (journal.folder / "incomplete.json").exists():
        raise ValueError("Run contains an incomplete marker")
    context = {
        "task": protocol["task"],
        "protocol": protocol.get("protocol"),
        "model": provider["model"],
        "tag": provider["tag"],
        "provider": provider["provider"],
        "steps": protocol.get("steps"),
        "arms": sorted(arms),
        "quantization": provider.get("quantization"),
        "budget_plan": protocol.get("budget_plan"),
        "max_calls": protocol.get("max_calls"),
        "usd": protocol.get("usd"),
        "ouroboros": protocol.get("ouroboros"),
        "gepa": protocol.get("gepa"),
        "code": protocol.get("code"),
        "document_ids": sorted(ids),
        "train_ids": sorted(train),
        "validation_ids": sorted(val),
        "corpus_manifest_sha256": sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest(),
    }
    return {
        "run": str(journal.folder),
        "search_seed": protocol["seed"],
        "sha256": journal.hashes,
        "rows": rows,
        "context": context,
    }


def analyze_runs(paths, left, right, *, replicates=10_000, seed=42, confidence="0.95"):
    if left == right:
        raise ValueError("Choose two different arms")
    runs = []
    context = None
    seen = set()
    for path in paths:
        folder = Path(path).resolve()
        if folder in seen:
            raise ValueError("Each search run directory may be included only once")
        seen.add(folder)
        try:
            run = load_complete_run(folder)
            if left not in run["rows"] or right not in run["rows"]:
                raise ValueError("Both requested arms must be present in every run")
            if context is not None and context != run["context"]:
                raise ValueError(
                    "Search repeats have different protocol, route or data"
                )
            context = run["context"]
            result = paired_bootstrap(
                run["rows"][left],
                run["rows"][right],
                replicates=replicates,
                seed=seed,
                confidence=confidence,
            )
        except (OSError, TypeError, ValueError) as exc:
            raise ValueError(f"{folder}: {exc}") from exc
        runs.append(
            {key: run[key] for key in ("run", "search_seed", "sha256")} | result
        )
    if not runs:
        raise ValueError("At least one complete search run is required")
    observed = [
        run["delta_micro_f1"] for run in runs if run["delta_micro_f1"] is not None
    ]
    return {
        "schema": "paired-document-bootstrap-v1",
        "method": "paired resampling with replacement; equal-tailed percentile interval",
        "unit": "document",
        "left": left,
        "right": right,
        "python": platform.python_version(),
        "context": context,
        "runs": runs,
        "between_search_runs": {
            "runs": len(runs),
            "distinct_search_seeds": len({run["search_seed"] for run in runs}),
            "defined_point_estimates": len(observed),
            "mean": mean(observed) if observed else None,
            "sample_standard_deviation": stdev(observed) if len(observed) > 1 else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", nargs="+", type=Path, help="completed real run directories"
    )
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42, help="document bootstrap seed")
    parser.add_argument("--confidence", default="0.95")
    args = parser.parse_args()
    try:
        result = analyze_runs(
            args.runs,
            args.left,
            args.right,
            replicates=args.replicates,
            seed=args.seed,
            confidence=args.confidence,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
