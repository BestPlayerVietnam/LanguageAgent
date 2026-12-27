"""Replay all trajectories from raw calls before loading any labels."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments import term_team as team
from experiments.ascend_boundaries import get_inputs, write
from experiments.ascend_team import MODELS5, SERIES, validate
from experiments.boundaries_score import f1
from languageagent.corpus import split

SMALL = MODELS5[:-1]
LARGE = MODELS5[-1]
N_BOOT = 50000
OTHERS = [a for a in team.ARMS if a != "full"]


def audit(folder, views, phrases, forms):
    read = lambda p: json.loads((folder / p).read_bytes())
    spec = read("protocol.json")
    validate(spec)
    assert spec["name"] == folder.name
    assert {k: v for k, v in spec.items() if k != "runtime"} == read("launch.json")
    records = {}
    seen = set()

    def replay(requests):
        out = {}
        for tag, (uid, query) in requests.items():
            ref = team.b.digest([uid, query])
            if ref not in records:
                item = read(f"raw/{ref}.json")
                assert item["prompt_tokens"] > 0 and item["tokens"] >= 0
                records[ref] = item
            out[tag] = ref, records[ref]
            seen.add(ref)
        return out

    rows = team.execute(views, phrases, forms, replay)
    assert len(list((folder / "rows").glob("*.json"))) == len(views)
    for i, row in enumerate(rows):
        assert read(f"rows/{i:03d}.json") == row
    assert seen == {p.stem for p in (folder / "raw").glob("*.json")}
    assert read("complete.json") == dict(n=len(views), calls=len(seen))
    usage = {}
    for arm in team.ARMS:
        refs = [key for row in rows for key in row["refs"][arm]]
        actions = [step for row in rows for step in row["trace"][arm]]
        usage[arm] = dict(logical_calls=len(refs), distinct_calls=len(set(refs)),
                          prompt_tokens=sum(records[k]["prompt_tokens"] for k in refs),
                          generated_tokens=sum(records[k]["tokens"] for k in refs),
                          executed=dict(Counter(x["executed"] for x in actions)),
                          delivered=dict(Counter(x["executed"] for x in actions if x["visible"])),
                          routes=dict(Counter("".join(x["executed"] for x in r["trace"][arm])
                                              for r in rows)))
    return rows, dict(weights=spec["manifest"], packages=spec["packages"], arms=usage,
                      calls=len(seen), prompt_tokens=sum(r["prompt_tokens"] for r in records.values()),
                      generated_tokens=sum(r["tokens"] for r in records.values()))


def bootstrap(n):
    rng = np.random.default_rng(42)
    w = np.zeros((N_BOOT, n), dtype=np.int64)
    np.add.at(w, (np.arange(N_BOOT)[:, None], rng.integers(n, size=(N_BOOT, n))), 1)
    return w


def summary(samples, delta, family):
    tail = .025 / family
    intervals = np.quantile(samples, [.025, .975, tail, 1 - tail])
    return dict(delta=float(delta), ci95=intervals[:2].tolist(),
                bonferroni95=intervals[2:].tolist(), family=family)


def score(rows, gold, w):
    scores, stats, pred, valid, boot = {}, {}, {}, {}, {}
    for arm in team.ARMS:
        valid[arm] = np.array([arm in r["pred"] for r in rows])
        pred[arm] = [set(map(tuple, r["pred"].get(arm, []))) for r in rows]
        counts = np.array([[len(g & p), len(p-g), len(g-p)]
                           for p, g in zip(pred[arm], gold, strict=True)], dtype=np.int64)
        stats[arm] = counts
        tp, fp, fn = map(int, counts.sum(0))
        scores[arm] = dict(tp=tp, fp=fp, fn=fn, micro=float(f1(counts.sum(0))),
                           precision=100*tp/(tp+fp) if tp+fp else None, recall=100*tp/(tp+fn),
                           empty=sum(int(ok and not p) for p, ok in zip(pred[arm], valid[arm])),
                           failures=dict(Counter(r["failed"][arm] for r in rows if arm in r["failed"])))
        boot[arm] = f1(w @ counts)
    pairs = {}
    for other in OTHERS:
        both = valid["full"] & valid[other]
        gains = losses = changed = rerouted = 0
        for g, a, z, ok, row in zip(gold, pred["full"], pred[other], both, rows):
            if ok:
                gains += len((a & g) - z)
                losses += len((z & g) - a)
                changed += int(a != z)
                path = lambda k: [x["executed"] for x in row["trace"][k]]
                rerouted += int(bool(path(other)) and path("full") != path(other))
        item = summary(boot["full"] - boot[other], scores["full"]["micro"] - scores[other]["micro"],
                       len(OTHERS) * len(MODELS5))
        item.update(valid=int(both.sum()), changed=changed, correct_added=gains, correct_lost=losses,
                    routes_changed=rerouted)
        if both.any() and sum(len(g) for g, ok in zip(gold, both) if ok):
            item["valid_delta"] = float(f1(stats["full"][both].sum(0)) - f1(stats[other][both].sum(0)))
        pairs[other] = item
    return dict(scores=scores, full_minus=pairs), boot


def evaluate(runs, docs):
    gold = [set(map(tuple, d["terms"])) for d in docs]
    assert all(len(g) == len(d["terms"]) for g, d in zip(gold, docs))
    w = bootstrap(len(docs))
    models, boot = {}, {}
    for name in MODELS5:
        rows, usage = runs[name]
        models[name], boot[name] = score(rows, gold, w)
        models[name]["usage"] = usage

    def mean_contrast(arm, family):
        samples = np.mean([boot[m]["full"] - boot[m][arm] for m in SMALL], axis=0)
        effect = np.mean([models[m]["full_minus"][arm]["delta"] for m in SMALL])
        return summary(samples, effect, family)

    secondary = [a for a in OTHERS if a != "serial6"]
    transfer = {}
    for m in SMALL:
        for a in ("direct", "rich"):
            samples = boot[m]["full"] - boot[LARGE][a]
            delta = models[m]["scores"]["full"]["micro"] - models[LARGE]["scores"][a]["micro"]
            transfer[m + "_vs_27B_" + a] = summary(samples, delta, 2 * len(SMALL))
    return dict(documents=len(docs), gold=sum(map(len, gold)), bootstrap=N_BOOT,
                primary_small_full_minus_serial6=mean_contrast("serial6", 1),
                secondary_small_full_minus={a: mean_contrast(a, len(secondary)) for a in secondary},
                small_full_vs_large=transfer, models=models)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required for auditing")
    views, cache = get_inputs()
    forms = team.morphology()
    runs = {m: audit(SERIES / m, views, cache, forms) for m in MODELS5}
    assert len({usage["weights"] for _, usage in runs.values()}) == len(MODELS5)
    assert all(usage["packages"] == runs[LARGE][1]["packages"] for _, usage in runs.values())
    docs = split(Path("data"), "train", "ner")
    assert [dict(id=d["id"], tokens=d["tokens"]) for d in docs] == views
    result = evaluate(runs, docs)
    json.dumps(result, allow_nan=False)
    path = SERIES / "scores.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == result
    else:
        write(path, result)
    print("AUDITED", result["documents"], result["gold"], result["primary_small_full_minus_serial6"])


if __name__ == "__main__":
    main()
