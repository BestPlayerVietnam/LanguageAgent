"""Blind replay followed by paired inference on documents, once all five models finish."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

from experiments.team_score import bootstrap, summary, N_BOOT, f1
from languageagent.corpus import split
from .run import MODELS5, PARENT, SERIES, checked, get_inputs, morphology, p, read, run_one, save

SMALL = MODELS5[:-1]
LARGE = MODELS5[-1]
OLD = ("direct", "rich", "serial6", "full")
PRIMARY = {
    "format": ("id_plain", "bio_plain"),
    "message": ("id_agent", "id_hidden"),
    "routing": ("id_agent", "id_permuted"),
}
SECONDARY = {
    "bio_message": ("bio_agent", "bio_hidden"),
    "interaction": ("id_agent", "id_hidden", "bio_agent", "bio_hidden"),
    "format_hidden": ("id_hidden", "bio_hidden"),
    "format_visible": ("id_agent", "bio_agent"),
    "plan_only": ("id_hidden", "id_plain"),
    "combined": ("id_agent", "id_plain"),
    "vs_semantic": ("id_agent", "id_semantic"),
    "vs_boundary": ("id_agent", "id_boundary"),
    "independence": ("id_agent", "id_exposed"),
    "klan": ("id_agent", "id_no_klan"),
    **{"vs_v1_"+a: ("id_agent", "v1_"+a) for a in OLD},
}
PAIRS = PRIMARY | SECONDARY


def audit(name, views, cache, forms):
    folder = SERIES/name
    spec = read(folder/"protocol.json")
    checked(name, spec)
    assert {k: v for k, v in spec.items() if k != "runtime"} == read(folder/"launch.json")
    rows = []
    actual = Counter()
    plans = Counter()
    usage = {a: Counter() for a in p.ARMS}
    assert sorted(f.name for f in (folder/"rows").glob("*.json")) == [
        f"{i:03d}.json" for i in range(len(views))]
    for i, v in enumerate(views):
        r, ledger = run_one(name, i, v, cache, forms)
        parent = read(PARENT/name/"rows"/f"{i:03d}.json")
        assert parent["id"] == r["id"] == v["id"]
        assert parent["refs"]["full"][:len(r["seeds"])] == r["seeds"]
        calls = set(ledger)-set(r["seeds"])
        actual.update(calls=len(calls), failures=len(r["failed"]),
                      prompt=sum(ledger[k]["prompt_tokens"] for k in calls),
                      generated=sum(ledger[k]["tokens"] for k in calls))
        assert set(r["pred"]).isdisjoint(r["failed"])
        assert set(r["pred"]) | set(r["failed"]) == set(p.ARMS)
        for a in p.ARMS:
            keys = r["seeds"] + r["refs"][a]
            usage[a].update(logical=len(keys), unique=len(set(keys)),
                            prompt=sum(ledger[k]["prompt_tokens"] for k in keys),
                            generated=sum(ledger[k]["tokens"] for k in keys))
        covers = {"pool": set(), "no_klan": set()}
        for panel in r["panels"]:
            covers[panel["pool"]].update((x["lo"], x["hi"]) for x in panel["items"])
            if panel["pool"] == "pool" and "id_agent" in panel["routes"]:
                vroute = panel["routes"]["id_agent"]
                plans.update(vroute)
                plans["panels"] += 1
                for other in ("id_hidden", "bio_hidden", "bio_agent"):
                    if other in panel["routes"]:
                        assert vroute == panel["routes"][other]
                if "id_permuted" in panel["routes"]:
                    alt = panel["routes"]["id_permuted"]
                    plans["permuted_changes"] += sum(a != b for a,b in zip(vroute, alt, strict=True))
        if "id_permuted" in r["pred"]:
            hist = lambda a: Counter("".join(u["routes"][a] for u in r["panels"] if u["pool"] == "pool"))
            assert hist("id_permuted") == hist("id_agent")
        for a in OLD:
            if a in parent["pred"]:
                r["pred"]["v1_"+a] = parent["pred"][a]
            else:
                r["failed"]["v1_"+a] = parent["failed"][a]
        rows.append((r["pred"], r["failed"], covers))
    assert read(folder/"complete.json") == dict(n=len(views), calls=actual["calls"], errors=actual["failures"])
    return rows, dict(actual=dict(actual), plans=dict(plans), usage=usage, weights=spec["manifest"],
                      packages=spec["packages"])


def metrics(rows, gold, w):
    scores, stats, pred, valid, boot = {}, {}, {}, {}, {}
    total = sum(map(len, gold))
    for a in (*p.ARMS, *("v1_"+a for a in OLD)):
        valid[a] = np.array([a in r for r, _, _ in rows])
        sets = pred[a] = [set(map(tuple, r.get(a, []))) for r, _, _ in rows]
        c = stats[a] = np.array([[len(g&s), len(s-g), len(g-s)]
                                 for s,g in zip(sets, gold, strict=True)], dtype=np.int64)
        tp, fp, fn = map(int, c.sum(0))
        scores[a] = dict(micro=float(f1(c.sum(0))), tp=tp, fp=fp, fn=fn,
                         precision=100*tp/(tp+fp) if tp+fp else None, recall=100*tp/total,
                         failures=dict(Counter(f[a] for _, f, _ in rows if a in f)))
        boot[a] = f1(w@c)
    cover = {}
    for pool in ("pool", "no_klan"):
        hits = Counter(b-a == 1 for (_, _, q), g in zip(rows, gold) for a,b in g & q[pool])
        cover[pool] = dict(candidates=sum(len(q[pool]) for _,_,q in rows),
                           single=hits[True], multi=hits[False], recall=100*sum(hits.values())/total)
    comparisons, samples = {}, {}
    for key, names in PAIRS.items():
        terms = list(zip((1, -1, -1, 1), names))
        diff = sum(s*scores[n]["micro"] for s,n in terms)
        samples[key] = sum(s*boot[n] for s,n in terms)
        rec = summary(samples[key], diff, len(PAIRS)*len(MODELS5))
        both = np.logical_and.reduce([valid[n] for n in names])
        rec.update(valid=int(both.sum()), arms=names)
        if any(ok and g for ok,g in zip(both, gold)):
            rec["valid_delta"] = float(sum(s*f1(stats[n][both].sum(0)) for s,n in terms))
        if len(names)==2:
            changed = added = lost = 0
            for x,y,g,ok in zip(pred[names[0]], pred[names[1]], gold, both):
                if ok:
                    changed += int(x != y)
                    added += len((x-y)&g)
                    lost += len((y-x)&g)
            rec.update(changed=changed, correct_added=added, correct_lost=lost)
        comparisons[key] = rec
    return dict(scores=scores, contrasts=comparisons, coverage=cover), samples, boot


def evaluate(runs, docs):
    gold = [set(map(tuple, d["terms"])) for d in docs]
    w = bootstrap(len(docs))
    models, samples, boot = {}, {}, {}
    for model in MODELS5:
        rows, log = runs[model]
        models[model], samples[model], boot[model] = metrics(rows, gold, w)
        models[model]["log"] = log
    means = {}
    for key in PAIRS:
        effects = np.mean([samples[m][key] for m in SMALL], axis=0)
        delta = np.mean([models[m]["contrasts"][key]["delta"] for m in SMALL])
        means[key] = summary(effects, delta, len(PRIMARY) if key in PRIMARY else len(SECONDARY))
    comparisons = {}
    for m in SMALL:
        for a in ("v1_direct", "v1_rich", "id_agent"):
            delta = models[m]["scores"]["id_agent"]["micro"] - models[LARGE]["scores"][a]["micro"]
            comparisons[m+"_vs_27B_"+a] = summary(boot[m]["id_agent"]-boot[LARGE][a], delta, 3*len(SMALL))
    return dict(documents=len(docs), bootstrap=N_BOOT, gold=sum(map(len,gold)),
                gold_single=sum(b-a==1 for g in gold for a,b in g), models=models, small=means,
                primary=list(PRIMARY), small_vs_large=comparisons)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    views, cache = get_inputs()
    forms = morphology()
    runs = {m: audit(m, views, cache, forms) for m in MODELS5}
    assert len({log["weights"] for _,log in runs.values()}) == 5
    assert all(log["packages"] == runs[LARGE][1]["packages"] for _,log in runs.values())
    docs = split(Path("data"), "train", "ner")
    assert [dict(id=d["id"], tokens=d["tokens"]) for d in docs] == views
    assert all(len(set(map(tuple,d["terms"]))) == len(d["terms"]) for d in docs)
    results = evaluate(runs, docs)
    previous = read(PARENT/"scores.json")
    for m in MODELS5:
        for arm in OLD:
            for field in ("tp", "fp", "fn", "micro"):
                assert results["models"][m]["scores"]["v1_"+arm][field] == previous["models"][m]["scores"][arm][field]
    save(SERIES/"scores.json", results)
    print("AUDIT OK", json.dumps({k: results["small"][k] for k in PRIMARY}), flush=True)


if __name__ == "__main__":
    main()
