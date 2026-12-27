"""Replay both formats before opening train labels. Paired, shared resampling."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from experiments.term_v3 import score as original, study as source_study
from . import run, study


def audit(model, views, cache):
    base = run.SERIES / model
    spec = run.descriptor(model)
    if (run.read(base/"launch.json") != spec
            or run.read(base/"protocol.json") != spec | {"observed": spec["runtime"]}):
        raise ValueError("Mismatched manifests")
    expected = {f"{i:03d}" for i in range(len(views))}
    if ({f.name for f in (base/"rows").iterdir()} != {k+".json" for k in expected}
            or {f.name for f in (base/"raw").iterdir()} - expected):
        raise ValueError("Unexpected document tree")
    rows, parent_rows = [], []
    usage, physical = defaultdict(Counter), Counter()
    result = run.empty()
    for i, v in enumerate(views):
        row, raw, parent, native = run.execute(model, i, v, cache)
        run.update(result, row)
        rows.append(row)
        parent_rows.append(parent)
        for rec in native.values():
            physical.update(calls=1, prompt=rec["prompt_tokens"], generated=rec["tokens"])
        for k, (_, cell, _) in zip(study.KEYS, study.ARMS, strict=True):
            keys = list(row["seeds"])
            for g in row["groups"]:
                keys.append(g["plan"])
                if g["pivot"] is None:
                    continue
                signal = g["signals"][g["pivot"]]
                if cell != "blind":
                    keys.append(signal["ref"])
                if "bit" not in signal and cell != "blind" and not cell.startswith("pre_"):
                    continue
                keys.append(g["table"][k][signal.get("bit", "N")]["ref"])
            usage[k].update(calls=len(keys), unique=len(set(keys)),
                            prompt=sum(raw[r]["prompt_tokens"] for r in keys),
                            generated=sum(raw[r]["tokens"] for r in keys))
    if (result != run.read(base/"complete.json") or physical["calls"] != result["calls"]
            or result["calls"] != result["matched"]):
        raise ValueError("Bad completion or pairing count")
    return (rows, dict(logical=usage, physical=physical, checks=result["checks"],
                       matched=result["matched"], runtime=spec["runtime"],
                       manifest=spec["id_spec"]["manifest"])), parent_rows


def common_valid(rows, gold, terms):
    """Descriptive sensitivity only. Same documents across formats, terms and orders."""
    signs = (1, -1, -1, 1)
    keys = [(f"{term}/{o}", s/len(source_study.ORDERS))
            for o in source_study.ORDERS for term, s in zip(terms, signs)]
    keep = [i for i in range(len(gold))
            if all(k in group[i]["pred"] for group in rows for k, _ in keys)]
    result = {"common_valid": len(keep)}
    if not any(gold[i] for i in keep):
        return result
    effects = []
    for group in rows:
        effect = 0.
        for key, coef in keys:
            counts = np.zeros(3)
            for i in keep:
                pred = original.span_set(group[i]["pred"][key])
                counts += (len(pred & gold[i]), len(pred), len(gold[i]))
            effect += coef * original.micro(counts)
        effects.append(float(effect))
    return dict(result, valid_delta=effects[0] - effects[1])


def contrast_report(bio_rows, id_rows, docs, bio, reference):
    """Report BIO minus ID for all arms and the interaction for every V3 contrast."""
    gold = [original.span_set(d["terms"]) for d in docs]
    w = original.bootstrap(len(docs))
    # ID comes from a JSON report, BIO still has tuple-valued contrast definitions.
    if json.dumps(bio["families"], sort_keys=True) != json.dumps(reference["families"], sort_keys=True):
        raise ValueError("Changed contrast families")
    families = bio["families"]
    contrasts = {k:v for pairs in families.values() for k,v in pairs.items()}
    names = sorted({"/".join((level, cell)) for level, cell, _ in study.ARMS})
    interactions = {k: {} for k in families}
    by_arm, model_results = {}, {}
    samples, points = defaultdict(dict), defaultdict(dict)
    for m in run.MODELS:
        rows = (bio_rows[m][0], id_rows[m])
        if any([r["id"] for r in group] != [d["id"] for d in docs] for group in rows):
            raise ValueError("Unpaired documents")
        evaluated, dist = [], []
        for group, target in zip(rows, (bio, reference), strict=True):
            metrics, draws = original.metrics(group, gold, w, "pool", contrasts)
            if metrics["scores"] != target["models"][m]["scores"]:
                raise ValueError("Cannot reproduce source scores")
            evaluated.append(metrics)
            dist.append(draws)
        for key in contrasts:
            if key not in dist[0] or key not in dist[1]:
                continue
            samples[key][m] = dist[0][key] - dist[1][key]
            points[key][m] = (evaluated[0]["contrasts"][key]["delta"]
                              - evaluated[1]["contrasts"][key]["delta"])
        for key in names:
            vals, arrays = [], []
            for group in rows:
                value, draws = 0., 0.
                for order in source_study.ORDERS:
                    pred = [original.span_set(r["pred"].get(f"{key}/{order}", [])) for r in group]
                    mat = np.array([(len(x & y), len(x), len(y))
                                    for x, y in zip(pred, gold, strict=True)], dtype=float)
                    value += original.micro(mat.sum(0)) / 2
                    draws += original.micro(w @ mat) / 2
                vals.append(value)
                arrays.append(draws)
            samples[key][m] = arrays[0] - arrays[1]
            points[key][m] = vals[0] - vals[1]
        model_results[m] = {k: original.summary(samples[k][m], points[k][m],
                            len(run.MODELS)*(len(contrasts)+len(names)))
                            for k in (*contrasts, *names) if m in samples[k]}
        for k, record in model_results[m].items():
            terms = contrasts.get(k, (k,))
            if not any(t.startswith("null/") for t in terms):
                record.update(common_valid(rows, gold, terms))

    def combine(k, n):
        small = run.MODELS[:-1]
        if any(m not in samples[k] for m in small):
            return {"unavailable": "incomplete counterfactual data"}
        return original.summary(np.mean([samples[k][m] for m in small], axis=0),
                                np.mean([points[k][m] for m in small]), n)

    for name in names:
        by_arm[name] = combine(name, len(names))
    for family, pairs in families.items():
        interactions[family] = {k: combine(k, len(pairs)) for k in pairs}
    return dict(direction="BIO minus ID", small_by_arm=by_arm, small_interactions=interactions,
                models=model_results)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    views, cache = run.source.v2.get_inputs()
    bio_rows, id_rows = {}, {}
    reference = run.read(run.PARENT/"scores.json")
    for model in run.MODELS:
        bio_rows[model], id_rows[model] = audit(model, views, cache)
        log = bio_rows[model][1]
        for k, usage in log["logical"].items():
            parent = reference["models"][model]["log"]["logical"][k]
            if any(usage[field] != parent[field] for field in ("calls", "unique", "prompt")):
                raise ValueError("Logical requests or input lengths differ")
        print("replayed", model, log["matched"], flush=True)
    docs = original.split(Path("data"), "train", "ner")
    if len(docs) != 79 or views != [dict(id=d["id"], tokens=d["tokens"]) for d in docs]:
        raise ValueError("Changed training inputs")
    results = original.evaluate(bio_rows, docs, "pool")
    results["format_pair"] = contrast_report(bio_rows, id_rows, docs, results, reference)
    results["parent_sha256"] = run.sha(run.PARENT/"scores.json")
    run.save(run.SERIES/"scores.json", results)
    print("AUDITED BIO", results["format_pair"]["small_interactions"]["primary"], flush=True)


if __name__ == "__main__":
    main()
