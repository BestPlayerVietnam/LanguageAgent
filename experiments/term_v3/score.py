"""Replay all raw messages without labels, then score paired document contrasts."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.team_score import bootstrap, summary, split
from . import diagnostics as d, protocol, run, study
from .branches import ORDERS, Panel

P = "short/pre_linked"
M = "real/pre_linked"
PRIMARY = {"v3_over_consultation": (P, "short/direct")}
MECHANISM = {
    "conceal": (P, "short/post_linked"),
    "connected": (P, "short/pre_anchor"),
    "pivot": ("short/pre_anchor", "short/pre_free"),
    "consult": (P, "short/blind"),
    "bit_assignment": (P, "null/bit"),
    "question_choice": (P, "null/question"),
}
MEMORY = {
    "total": (M, P),
    "payload": (M, "mask/pre_linked"),
    "alignment": (M, "shuffle/pre_linked"),
    "padding": ("pad/pre_linked", P),
    "addresses": ("mask/pre_linked", "pad/pre_linked"),
    "first_draft": (M, "b/pre_linked"),
    "second_draft": (M, "a/pre_linked"),
    "memory_x_protocol": (M, "mask/pre_linked", "real/direct", "mask/direct"),
    "memory_x_observation": ("real/direct", "mask/direct", "real/blind", "mask/blind"),
    "combined_over_direct": (M, "real/direct"),
}
SCOPE = {
    "local_only": ("local/pre_linked", "mask/pre_linked"),
    "outside_only": ("outside/pre_linked", "mask/pre_linked"),
    "outside_given_local": (M, "local/pre_linked"),
    "local_given_outside": (M, "outside/pre_linked"),
    "local_x_outside": (M, "local/pre_linked", "outside/pre_linked", "mask/pre_linked"),
}
DIAGNOSTIC = {
    "representation": ("short/post_free", "short/direct"),
    "advice_alone": ("short/direct", "short/blind"),
    "interaction": (P, "short/pre_anchor", "short/post_linked", "short/post_anchor"),
}


def audit(name, pool):
    base = run.SERIES[pool] / name
    meta = run.read(base / "protocol.json")
    start = run.descriptor(name, meta["devices"], pool)
    if start != run.read(base / "launch.json") or start != {
            k: v for k, v in meta.items() if k != "runtime"}:
        raise ValueError("Protocol changed")
    run.check_runtime(meta["runtime"], start)
    views, cache = run.v2.get_inputs()
    expected = {f"{i:03d}" for i in range(len(views))}
    if ({f.name for f in (base / "rows").iterdir()} != {i + ".json" for i in expected}
            or {f.name for f in (base / "raw").iterdir()} - expected):
        raise ValueError("Missing or orphan documents")
    result = dict(n=0, calls=0, errors=0, checks=0)
    usage, physical = defaultdict(Counter), Counter()
    rows = []
    for i, v in enumerate(views):
        row, raw = run.run_one(base, name, i, v, cache, pool)
        result["n"] += 1
        result["calls"] += row["calls"]
        result["checks"] += row["length_checks"]
        result["errors"] += len(row["failed"])
        for ref, rec in raw.items():
            if ref not in row["seeds"]:
                physical.update(calls=1, prompt=rec["prompt_tokens"], generated=rec["tokens"])
        for level, cell, order in study.arms(pool):
            name_key = study.key(level, cell, order)
            refs = list(row["seeds"])
            for group in row["groups"]:
                refs.append(group["plan"])
                if group["pivot"] is None:
                    continue
                signal = group["signals"][group["pivot"]]
                if cell != "blind":
                    refs.append(signal["ref"])
                if "bit" not in signal and cell not in ("blind",) and not cell.startswith("pre_"):
                    continue
                refs.append(group["table"][name_key][signal.get("bit", "N")]["ref"])
            usage[name_key].update(calls=len(refs), unique=len(set(refs)),
                                   prompt=sum(raw[r]["prompt_tokens"] for r in refs),
                                   generated=sum(raw[r]["tokens"] for r in refs))
        rows.append(row)
    if run.read(base / "complete.json") != result or physical["calls"] != result["calls"]:
        raise ValueError("Bad completion manifest")
    return rows, dict(logical=usage, physical=physical, checks=result["checks"],
                      runtime=meta["runtime"], manifest=meta["manifest"])


def span_set(value):
    return frozenset(map(tuple, value))


def nulls(row, order, gold, diagnostic):
    """Keep factual scores if an alternative failed. Never impute a missing bit."""
    panels, responses, bits, all_predictions = [], [], [], []
    missing_response = missing_pivot = False
    for group in row["groups"]:
        q = group["pivot"]
        if q is None or "bit" not in group["signals"][q]:
            return {}
        panel = Panel(tuple(map(tuple, group["catalog"])), q)
        bit = group["signals"][q]["bit"]
        bits.append(bit)
        panels.append(panel)
        diagnostic.update(pivots=1, correct_bits=int((panel.spans[q] in gold) == (bit == "Y")))
        pair = group["table"][P + "/" + order]
        if any("error" in pair[b] for b in "NY"):
            missing_response = True
        else:
            response = protocol.Response(*(span_set(pair[b]["value"]) for b in "NY"))
            responses.append(response)
            diagnostic["invariant"] += response.no == response.yes
            diagnostic["valid_pairs"] += 1
        options = {}
        for j, entry in enumerate(group["alternatives"]):
            sign = group["signals"][j].get("bit")
            if sign is None or "error" in entry[order][sign]:
                missing_pivot = True
            else:
                options[j] = span_set(entry[order][sign]["value"])
        all_predictions.append(options)
        for level in ("short", "real"):
            for cell in ("direct", "pre_free", "pre_anchor", "pre_linked", "post_linked"):
                name = study.key(level, cell, order)
                if name not in group["table"]:
                    continue
                record = group["table"][name]
                if any("error" in record[b] for b in "NY"):
                    diagnostic[name + "/incomplete"] += 1
                    continue
                pair_response = protocol.Response(*(span_set(record[b]["value"]) for b in "NY"))
                changes = d.response_changes(panel, pair_response, bit, gold)
                for part in ("anchor_component", "other_components"):
                    for field, number in changes[part].items():
                        diagnostic[f"{name}/{part}/{field}"] += number
    diagnostic["constant_documents"] += len(set(bits)) <= 1
    out = {}
    if not missing_response:
        _, out["null/bit"] = d.matched_null(panels, responses, bits, gold)
    if not missing_pivot:
        _, out["null/question"] = d.uniform_question(panels, all_predictions, gold)
    return out


def micro(c):
    return 200 * c[..., 0] / (c[..., 1] + c[..., 2])


def paired_edits(rows, gold, pool):
    """Per-document edit counts. A missing prediction is never an editor action."""
    pairs = {"protocol": ("short/blind", P, "short/direct")}
    if pool == "pool":
        pairs["memory"] = ("mask/pre_linked", M, "mask/pre_linked")
    outputs = {}
    for label, (base, new, control) in pairs.items():
        if any(f"{k}/{order}" not in row["pred"] for row in rows
               for order in ORDERS for k in (base, new, control)):
            continue
        out = np.zeros((len(rows), 2))
        for i, (row, g) in enumerate(zip(rows, gold, strict=True)):
            for order in ORDERS:
                before = span_set(row["pred"][f"{base}/{order}"])
                for sign, k in ((1, new), (-1, control)):
                    x = d.edits(before, span_set(row["pred"][f"{k}/{order}"]), g)
                    out[i, 0] += sign * (x["added_true"] + x["removed_false"])
                    out[i, 1] += sign * (x["removed_true"] + x["added_false"])
        outputs[label] = out / len(ORDERS)
    return outputs


def edit_report(audited, gold, weights, pool):
    """Macro average across small models. Same paired resamples as for F1."""
    small = run.MODELS[:-1]
    vectors = {m: paired_edits(audited[m][0], gold, pool) for m in small}
    out = {}
    for label in (("protocol", "memory") if pool == "pool" else ("protocol",)):
        if any(label not in vectors[m] for m in small):
            out[label] = {"unavailable": "incomplete factual decisions"}
            continue
        effect = np.mean([vectors[m][label] for m in small], axis=0)
        draws = weights @ effect / len(gold)
        out[label] = {k: summary(draws[:, j], effect[:, j].mean(), 2)
                      for j, k in enumerate(("helpful", "harmful"))}
    return out


def metrics(rows, gold, weights, pool, contrasts):
    diagnostics, failures = defaultdict(Counter), Counter()
    arrays, valid = defaultdict(list), defaultdict(list)
    for row, g in zip(rows, gold, strict=True):
        failures.update(row["failed"].keys())
        diagnostics["memory"].update(candidates=len(row["shuffle"]),
                                     changed=row["changed_votes"], groups=len(row["groups"]),
                                     unchanged_doc=int(row["changed_votes"] == 0))
        for level, cell, order in study.arms(pool):
            key = study.key(level, cell, order)
            pred = span_set(row["pred"].get(key, []))
            arrays[key].append((len(pred & g), len(pred), len(g)))
            valid[key].append(key in row["pred"])
            blind = study.key(level, "blind", order)
            if key in row["pred"] and blind in row["pred"]:
                diagnostics[key].update(d.edits(span_set(row["pred"][blind]), pred, g))
        for order in ORDERS:
            if pool == "pool":
                actual = row["pred"].get(f"{M}/{order}")
                hidden = row["pred"].get(f"mask/pre_linked/{order}")
                if actual is not None and hidden is not None:
                    counter = diagnostics[f"memory_vs_mask/{order}"]
                    counter.update(d.edits(span_set(hidden), span_set(actual), g))
                    counter["valid"] += 1
            control = nulls(row, order, g, diagnostics[order])
            for tag in ("null/bit", "null/question"):
                key = tag + "/" + order
                c = control.get(tag)
                if c is not None:
                    arrays[key].append((float(c.tp), float(c.predicted), c.actual))
                else:
                    arrays[key].append((0, 0, len(g)))
                valid[key].append(c is not None)
    scores, samples, matrices = {}, {}, {}
    for name, items in arrays.items():
        if name.startswith("null/") and not all(valid[name]):
            continue
        a = matrices[name] = np.asarray(items, dtype=float)
        total = a.sum(0)
        scores[name] = dict(micro=float(micro(total)), tp=float(total[0]),
                            predicted=float(total[1]), gold=int(total[2]),
                            valid=sum(valid[name]))
        samples[name] = micro(weights @ a)
    deltas, draws = {}, {}
    for label, terms in contrasts.items():
        indices = [(sign/len(ORDERS), term + "/" + o) for o in ORDERS
                   for sign, term in zip((1, -1, -1, 1), terms)]
        if any(k not in scores for _, k in indices):
            deltas[label] = {"unavailable": "incomplete counterfactual data"}
            continue
        draw = draws[label] = sum(s*samples[k] for s, k in indices)
        effect = sum(s*scores[k]["micro"] for s, k in indices)
        common = np.logical_and.reduce([valid[k] for _, k in indices])
        record = summary(draw, effect, len(contrasts)*len(run.MODELS))
        record["common_valid"] = int(common.sum())
        if any(g and ok for g, ok in zip(gold, common)):
            record["valid_delta"] = float(sum(s*micro(matrices[k][common].sum(0))
                                              for s, k in indices))
        deltas[label] = record
    return dict(scores=scores, failures=failures, diagnostics=diagnostics,
                contrasts=deltas), draws


def evaluate(audited, docs, pool):
    gold = [span_set(doc["terms"]) for doc in docs]
    weights = bootstrap(len(docs))
    families = {"primary": PRIMARY, "mechanism": MECHANISM, "diagnostic": DIAGNOSTIC}
    if pool == "pool":
        families["memory"] = MEMORY
        families["scope"] = SCOPE
    contrasts = {k: v for family in families.values() for k, v in family.items()}
    models, samples = {}, {}
    for name in run.MODELS:
        rows, log = audited[name]
        if [r["id"] for r in rows] != [d["id"] for d in docs]:
            raise ValueError("Document order mismatch")
        models[name], samples[name] = metrics(rows, gold, weights, pool, contrasts)
        models[name]["log"] = log
    small = {}
    for family, pairs in families.items():
        for k in pairs:
            if any(k not in samples[m] for m in run.MODELS[:-1]):
                small[k] = {"unavailable": "incomplete counterfactual data"}
                continue
            dist = np.mean([samples[m][k] for m in run.MODELS[:-1]], axis=0)
            effect = np.mean([models[m]["contrasts"][k]["delta"] for m in run.MODELS[:-1]])
            small[k] = summary(dist, effect, len(pairs)) | {"group": family}
    return dict(documents=len(docs), bootstrap=len(weights), pool=pool,
                gold=sum(map(len, gold)), families=families, small=small, models=models,
                edits_per_document=edit_report(audited, gold, weights, pool))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", choices=run.SERIES, default="pool")
    pool = parser.parse_args().pool
    if not __debug__:
        raise RuntimeError("Assertions required")
    audited = {m: audit(m, pool) for m in run.MODELS}
    views, _ = run.v2.get_inputs()
    docs = split(Path("data"), "train", "ner")
    if views != [dict(id=d["id"], tokens=d["tokens"]) for d in docs]:
        raise ValueError("Training manifest mismatch")
    result = evaluate(audited, docs, pool)
    run.save(run.SERIES[pool] / "scores.json", result)
    print("AUDITED", result["documents"], result["small"], flush=True)


if __name__ == "__main__":
    main()
