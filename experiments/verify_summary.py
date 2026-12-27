"""Recompute the reported point estimates from public aggregates, without model calls."""
import json
from decimal import Decimal, ROUND_HALF_UP
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def rounded(value):
    # Remove floating point drift before formatting an exact half-point tie.
    return Decimal(str(round(value, 10))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def check(actual, expected, label):
    if not isclose(actual, expected, abs_tol=1e-7):
        raise ValueError(f"{label}: computed {actual}, expected {expected}")


def micro(row, expected_gold):
    tp, fp, fn = (row[k] for k in ("tp", "fp", "fn"))
    if any(type(n) is not int or n < 0 for n in (tp, fp, fn)) or tp + fn != expected_gold:
        raise ValueError("Invalid mention counts")
    return 200 * tp / (2 * tp + fp + fn)


def terms(data):
    print("RuSERRC, 23 documents. Three executions per selected program (mean +/- sample SD).")
    for model, result in data["transfer_23"].items():
        runs = {arm: [micro(result[arm][str(i)], 349) for i in (42, 43, 44)]
                for arm in ("direct", "fixed", "ours")}
        check(mean(runs["ours"]) - mean(runs["fixed"]),
              result["ours_minus_fixed"]["delta_pp"], model)
        print(model, *(f"{k} {mean(v):.2f} +/- {stdev(v):.2f}" for k, v in runs.items()))
    print("RuSERRC, 79 documents. Micro-F1 per model, then equal-weight mean.")
    models = data["small_models"]
    if len(set(models)) != 4 or len(models) != 4:
        raise ValueError("Expected four distinct small models")
    for name, result in data["contrasts"].items():
        group = data[result["group"]]
        for rows in group.values():
            for row in rows.values():
                micro(row, 1167)
        arm, ref = result["arm"], result["reference"]
        def score(mode):
            return mean(micro(group[m][mode], 1167) for m in models)
        delta = score(arm) - score(ref)
        check(delta, result["delta_pp"], name)
        print(f"{name}: {score(ref):.2f} -> {score(arm):.2f} ({delta:+.2f} pp)")


def search(name, data, models):
    for metric in ("pair", "em"):
        def avg(arm):
            value = mean(data["scores"][m][arm][metric] for m in models)
            check(value, data["scores"]["small"][arm][metric], (name, metric, arm))
            return value
        for other in ("delayed", "shuffled", "blind"):
            diff = avg("early") - avg(other)
            check(diff, data["effects"]["small"][other][metric][0], (name, metric, other))
            print(f"{name} {metric}, early - {other}: {rounded(diff):+.2f} pp")


def main():
    data = read("results/ruserrc-contrasts.json")
    terms(data)
    models = data["small_models"]
    hot = read("docs/active-reading-scores.json")["results"]
    for kind in ("bridge", "comparison"):
        search(f"HotpotQA/{kind}", hot[kind], models)
    search("MultiQ", read("docs/active-search-scores.json")["results"], models)
    scores = read("docs/working-memory-scores.json")["primary"]["scores"]
    for arm in ("full", "unlabelled", "retry"):
        check(mean(scores[m][arm]["em"] for m in models), scores["small"][arm]["em"], arm)
        print(f"MultiQ memory {arm}: {scores['small'][arm]['em']:.2f} EM")
    print("OK. Point estimates only; raw data and bootstrap samples are not bundled.")


if __name__ == "__main__":
    main()
