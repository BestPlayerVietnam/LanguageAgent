"""Reconstruct outer-fold decoder parameters for a train-only forensic replay."""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from experiments.term_v6_precheck import a, b, study, MODELS, IDS, OUT, route
from experiments.term_v6 import decode

FOLDER = OUT.parent/"p11-decisions"


def fold_inputs(name):
    if name not in MODELS:
        raise ValueError("Outside Qwen precheck")
    report = b.read(OUT/"descriptive.json")
    path = OUT/name/"rows.json"
    if b.sha(path)!=report["rows"][name]:
        raise ValueError("Changed pilot predictions")
    views,data,_,_,folds,gold = a.source.paired(name,"train")
    forms = b.v2.morphology()
    raw = [b.read(b.ROOT/"bank"/name/"rows"/f"{i:03d}.json") for i in IDS]
    sealed = b.sealed(name,"pilot")
    if (b.sha(sealed)!=report["inputs"]["models"][name]["tape"] or
            b.source.digest(raw)!=b.read(sealed)["digest"]):
        raise ValueError("Bank digest mismatch")
    records = b.read(path)
    for i,r,t in zip(IDS,records,raw,strict=True):
        if (r["id"]!=views[i]["id"] or t["id"]!=r["id"] or r["fold"]!=folds[i] or
            r["trained"]!=[views[j]["id"] for j in IDS if folds[j]!=folds[i]]):
            raise ValueError("Fold or document mismatch")
    xs = [route.public(data[i][0],views[i],forms) for i in IDS]
    return (xs,[data[i][1].semantic for i in IDS],[t["table"] for t in raw],
            [folds[i] for i in IDS],[gold[i] for i in IDS],records)


def check(xs,sem,tables,records,i,weights):
    r = records[i]
    plan = tuple(route.Address(*p) for p in r["plan"])
    reps,logs,_ = study.expose(xs[i],plan,sem[i],tables[i])
    if b.source.digest(logs)!=b.source.digest(r["queries"]):
        raise ValueError("Observation order differs")
    for mode,rep in reps.items():
        for key,pred in decode.predict(rep,weights).items():
            if pred!=r["pred"][mode+"/"+key]:
                raise ValueError(f"Different {r['id']} {mode} {key}")
    return reps


def work(job):
    name,held = job
    xs,sem,tables,folds,y,records = fold_inputs(name)
    train,test,parts = study.partitions(folds,held)
    inner = {}
    for fit,ids in (parts,parts[::-1]):
        plans = route.plans([(xs[i],y[i],tables[i]) for i in fit],[xs[i] for i in ids])
        for i,plan in zip(ids,plans,strict=True):
            inner[i] = study.expose(xs[i],plan,sem[i],tables[i])[0]
    if set(inner)!=set(train):
        raise ValueError("Missing or leaked training records")
    weights = decode.fit([(inner[i],y[i]) for i in train])
    for i in test:
        check(xs,sem,tables,records,i,weights)
    out = FOLDER/name/(str(held)+".json")
    b.save(out,dict(held=held,train=train,test=test,weights=list(weights.items()),
                    pilot=b.sha(OUT/name/"rows.json")))
    print("verified",name,held,len(test),flush=True)


def freeze(x):
    return tuple(map(freeze,x)) if isinstance(x,list) else x


def load(name,folds,held):
    o = b.read(FOLDER/name/(str(held)+".json"))
    train,test,_ = study.partitions(folds,held)
    if (o["pilot"]!=b.sha(OUT/name/"rows.json") or o["held"]!=held or
            o["train"]!=train or o["test"]!=test):
        raise ValueError("Changed folds")
    return {freeze(k):v for k,v in o["weights"]}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    groups = sorted(set(fold_inputs(MODELS[0])[3]))
    with ProcessPoolExecutor(max_workers=min(6,os.cpu_count() or 1)) as ex:
        list(ex.map(work,[(m,h) for h in groups for m in MODELS]))
