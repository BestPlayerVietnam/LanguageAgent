"""Descriptive Qwen-only analysis of sealed V6 pilot tapes. Never writes a gate."""
from collections import Counter
from pathlib import Path
import numpy as np
from experiments.term_v6 import analysis as a, bank as b, redeploy, route, study

MODELS = b.MODELS[:3]
OUT = b.ROOT.parent/"p11-precheck-qwen"
IDS = b.PILOT


def check():
    if not __debug__ or a.manifest()!=b.read(a.REG):
        raise RuntimeError("Registered protocol changed")
    state = b.read(redeploy.STATE)
    seals = {}
    for name in MODELS:
        if state["stage"]=="pilot" and state["verified"].get(name)!=b.sha(b.sealed(name,"pilot")):
            raise ValueError("Missing or modified model tape")
        seals[name] = dict(tape=b.sha(b.sealed(name,"pilot")), runtime=redeploy.checked(name,"pilot"))
    return dict(models=seals, registration=b.sha(a.REG), script=b.sha(Path(__file__)),
                v4=b.sha(a.source.source.ROOT/"train"/"scores.json"))


def work(name):
    views,data,_,refs,folds,gold = a.source.paired(name,"train")
    forms = b.v2.morphology()
    tape = b.summary(name,"pilot")
    if tape!=b.read(b.sealed(name,"pilot")):
        raise ValueError("Raw reply audit failed")
    raw = [b.read(b.ROOT/"bank"/name/"rows"/f"{i:03d}.json") for i in IDS]
    if [r["id"] for r in raw]!=[views[i]["id"] for i in IDS]:
        raise ValueError("Mismatched document order")
    public = [route.public(data[i][0],views[i],forms) for i in IDS]
    print("verified",name,tape["calls"],flush=True)
    records = study.calculate(public,[data[i][1] for i in IDS],[r["table"] for r in raw],
              [gold[i] for i in IDS],[folds[i] for i in IDS],[refs[i]["draft_cost"] for i in IDS])
    for i,rec in zip(IDS,records,strict=True):
        if (rec["id"]!=views[i]["id"] or rec["fold"]!=folds[i] or
            rec["trained"]!=[views[j]["id"] for j in IDS if folds[j]!=folds[i]]):
            raise ValueError("Calibration leakage or mismatched document")
        for spans in rec["pred"].values():
            a.source.v4.DocumentTools.from_public(views[i],spans)
    p = OUT/name/"rows.json"
    b.save(p,records)
    print("replayed",name,len(records),flush=True)
    return name,b.sha(p)


def metrics(records, gold, w):
    stats,draws = {},{}
    for arm in study.KEYS:
        stats[arm],draws[arm] = study.measure([r["pred"][arm] for r in records],gold,w)
    use,events = {},Counter()
    for r in records:
        events.update(r["counts"])
        events["agency_changed_docs"] += int(r["pred"][study.A]!=r["pred"][study.F])
        for mode,log in r["queries"].items():
            use.setdefault(mode,Counter()).update(calls=2+r["semantic"]["queries"]+len(log["order"]),
                prompt=r["drafts"][0]+r["semantic"]["prompt"]+log["prompt"],
                generated=r["drafts"][1]+r["semantic"]["generated"]+log["generated"])
    if len(use)!=4 or len({u["calls"] for u in use.values()})!=1:
        raise ValueError("Unequal logical call budgets")
    return dict(scores=stats,diagnostics=events,usage=use),draws


def contrasts(values,draws,models,family):
    results = {}
    for key,arms in family.items():
        terms = list(zip((1,-1,-1,1),arms))
        delta = np.mean([sum(sign*values[m]["scores"][arm]["micro"] for sign,arm in terms)
                         for m in models])
        samples = np.mean([sum(sign*draws[m][arm] for sign,arm in terms) for m in models],axis=0)
        results[key] = study.score.summary(samples,delta,len(family))
    return results


def main():
    before = check()
    b.save(OUT/"inputs.json",before)
    hashes = a.source.jobs(MODELS,work,3)
    views,_,_,_,folds,gold = a.source.inputs("train")
    y = [gold[i] for i in IDS]
    groups = [folds[i] for i in IDS]
    w = study.weights(groups)
    values,draws = {},{}
    for m in MODELS:
        p = OUT/m/"rows.json"
        records = b.read(p)
        if hashes[m]!=b.sha(p) or [r["id"] for r in records]!=[views[i]["id"] for i in IDS]:
            raise ValueError("Invalid pilot output")
        values[m],draws[m] = metrics(records,y,w)
    means = {k:float(np.mean([values[m]["scores"][k]["micro"] for m in MODELS])) for k in study.KEYS}
    families = {"primary":study.PRIMARY,"secondary":study.SECONDARY}
    for key,family in families.items():
        for m in MODELS:
            values[m][key] = contrasts(values,draws,[m],family)
    if before!=check():
        raise ValueError("Registered inputs changed")
    result = dict(scope="exploratory-three-qwens-only",documents=len(y),blocks=len(set(groups)),
                  gold=sum(map(len,y)),draws=len(w),inputs=before,rows=hashes,models=values,means=means,
                  **{k:contrasts(values,draws,MODELS,f) for k,f in families.items()})
    b.save(OUT/"descriptive.json",result)
    print("descriptive only",b.sha(OUT/"descriptive.json"),flush=True)


if __name__=="__main__":
    main()
