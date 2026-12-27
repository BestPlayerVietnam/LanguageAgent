"""Post-hoc accounting only. Never pass the complete bank or gold to an agent."""
from collections import Counter
from pathlib import Path
from .term_v6_precheck import MODELS, OUT, IDS, a, b, route, study


def classify(table, row, gold, catalog):
    """Count unique intervals within one model and document."""
    def sample(side, pos):
        return table[side][pos-1][0]

    def proposals(orders):
        return {route.span(side,pos,z) for side,pos in orders if (z:=sample(side,pos))}

    n = len(row["plan"])
    path = row["queries"]["feedback"]["order"]
    control = row["queries"]["fixed"]["order"]
    if len(path)!=2*n or path[:n]!=control[:n]:
        raise ValueError("Unmatched path")
    all_cells = [(s,k+1) for s,values in enumerate(table) for k in range(len(values))]
    missing = gold-catalog
    first = proposals(path[:n])
    combined = proposals(path)
    fixed = proposals(control)
    chosen = set(map(tuple,row["pred"][study.A]))
    if chosen-(catalog|combined):
        raise ValueError("Unobserved interval in decision")
    counts = Counter(missing=len(missing),reachable=len(missing & proposals(all_cells)),
                     visible_first=len(missing & first),visible_feedback=len(missing & combined),
                     visible_fixed=len(missing & fixed),selected=len(chosen & missing),
                     false_selected=len(chosen-catalog-gold),visible_false=len(combined-catalog-gold),
                     second_new=len((combined-first) & missing),
                     fixed_second_new=len((fixed-first) & missing),
                     introduced_by_second=len((combined-first) & missing & chosen),
                     q1_false=len(first-catalog-gold),second_false=len(combined-first-catalog-gold),
                     cycle=0,cycle_correct=0)
    for j,((s,k),(t,d)) in enumerate(zip(path[:n],path[n:],strict=True)):
        z = sample(s,k)
        if t!=1-s or d!=(z or row["plan"][j][3]):
            raise ValueError("Wrong second address")
        if z and sample(t,d)==k:
            counts["cycle"] += 1
            counts["cycle_correct"] += int(route.span(s,k,z) in gold)
    return counts


def main():
    report = b.read(OUT/"descriptive.json")
    parent = a.source.source.ROOT/"train"
    hashes = b.read(parent/"scores.json")["rows"]
    views,_ = b.v2.get_inputs()
    docs = a.source.v4.split(Path("data"),"train","ner")
    total,models = Counter(),{}
    for name in MODELS:
        base = parent/name/"rows.json"
        current = OUT/name/"rows.json"
        if b.sha(base)!=hashes[name] or b.sha(current)!=report["rows"][name]:
            raise ValueError("Changed inputs")
        baseline = b.read(base)
        counts = Counter()
        for i,row in zip(IDS,b.read(current),strict=True):
            raw = b.read(b.ROOT/"bank"/name/"rows"/f"{i:03d}.json")
            if not (raw["id"]==row["id"]==baseline[i]["id"]==docs[i]["id"]==views[i]["id"]
                    and docs[i]["tokens"]==views[i]["tokens"]):
                raise ValueError("Mismatched documents")
            y = set(map(tuple,docs[i]["terms"]))
            cat = set(map(tuple,baseline[i]["catalog"]))
            counts.update(classify(raw["table"],row,y,cat))
        ref = report["models"][name]["diagnostics"]
        if (counts["cycle"]!=ref["returned"] or counts["selected"]!=ref[study.A+"_new_tp"]
                or counts["missing"]!=ref["missed_outside"]):
            raise ValueError("Coverage does not reproduce diagnostics")
        models[name] = counts
        total.update(counts)
    b.save(OUT/"coverage-qwen.json",dict(source=b.sha(OUT/"descriptive.json"),models=models,total=total))
    print(dict(total))


if __name__=="__main__":
    main()
