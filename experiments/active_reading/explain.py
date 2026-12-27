"""Descriptive decomposition after the pilots. No model selection or fitting."""
from collections import Counter
import json
import numpy as np
from . import score,score_search
from .data import ROOT,KEY,b
from .russian_data import DEST,KEY as RU_KEY


def paired_rows(rows,key,metric,base,kind):
    out = []
    for r in rows:
        gold = key[r["id"]]
        if kind is not None and gold["kind"]!=kind:
            continue
        def value(a):
            p = {r["first"],r["actions"][a]}==set(gold["pair"])
            m = metric(r["answers"][a],gold["answer"])[0]
            return int(p),int(m)
        a,b0 = value("early"),value(base)
        changed = int(r["actions"]["early"]!=r["actions"][base])
        if not changed and a!=b0:
            raise ValueError("Answer change without change in documents")
        out.append((r["id"],changed,a[0]-b0[0],a[1]-b0[1]))
    return out


def decompose(records):
    out = {}
    for d,tag in [(1,"pair_gained"),(-1,"pair_lost"),(0,"both_incomplete")]:
        # A changed action cannot preserve a correct pair given the shared first choice.
        counts = Counter(em for uid,c,p,em in records if c and p==d)
        out[tag] = dict(actions=sum(counts.values()),won=counts[1],lost=counts[-1],
                        net=counts[1]-counts[-1])
    out["all"] = dict(n=len(records),changed=sum(r[1] for r in records),
                      pair=sum(r[2] for r in records),em=sum(r[3] for r in records))
    if sum(out[t]["net"] for t in out if t!="all")!=out["all"]["em"]:
        raise ArithmeticError("Transition accounting")
    return out


def interaction(left,right):
    # Resample questions independently within the two disjoint strata, holding
    # every model's responses to each sampled question together.
    def array(groups):
        if any([r[0] for r in block]!=[r[0] for r in groups[0]] for block in groups):
            raise ValueError("Unpaired questions")
        return np.mean(np.array([[r[2:] for r in block] for block in groups]),axis=0)
    x,y = array(left),array(right)
    rng = np.random.default_rng(42)
    def draw(a):
        return a[rng.integers(len(a),size=(1000,len(a)))].mean(axis=1)
    draws = np.concatenate([draw(x)-draw(y) for _ in range(50)])
    diff = x.mean(axis=0)-y.mean(axis=0)
    return {k:[float(100*v) for v in (diff[i],*np.quantile(draws[:,i],[.025,.975]))]
            for i,k in enumerate(("pair","em"))}


def study(path):
    en = path==ROOT
    key = b.read(KEY if en else RU_KEY)
    if not (path/"scores.json").exists():
        raise ValueError("Complete the registered analysis first")
    results = b.read(path/"scores.json")
    rows = {}
    for m in b.MODELS:
        if b.sha(path/m/"answers.json")!=results["sources"][m]:
            raise ValueError("Unknown results")
        rows[m] = b.read(path/m/"answers.json")["predictions"]
    report = {}
    strata = {}
    for kind in (("bridge","comparison") if en else (None,)):
        label = kind or "multiq"
        report[label] = {}
        for base in (("delayed","lexical") if en else ("delayed","concat","single")):
            chunks = {m:paired_rows(v,key,score.metrics if en else score_search.evaluate,base,kind)
                      for m,v in rows.items()}
            summary = {m:decompose(block) for m,block in chunks.items()}
            small = [chunks[m] for m in b.MODELS[:-1]]
            if base=="delayed":
                strata[kind] = small
            summary["small"] = decompose([r for part in small for r in part])
            report[label][base] = summary
    if en:
        report["interaction"] = interaction(strata["bridge"],strata["comparison"])
    contrasts = {}
    kind = "bridge" if en else None
    ids = [r["id"] for r in rows[b.MODELS[-1]] if not en or key[r["id"]]["kind"]==kind]
    if not en:
        blocks = score_search.component_ids([key[uid]["pair"] for uid in ids])
    def values(m,a):
        lookup = {r["id"]:r["answers"][a] for r in rows[m]}
        fn = score.metrics if en else score_search.evaluate
        return np.array([fn(lookup[uid],key[uid]["answer"])[0] for uid in ids])
    large = b.MODELS[-1]
    for m in b.MODELS[:-1]:
        for arm in (("early","delayed","lexical","unlimited") if en else ("early","delayed","single","concat")):
            contrasts[m,arm] = values(m,"early")-values(large,arm)
        contrasts[m,"change_of_gap"] = contrasts[m,"early"]-(values(m,"delayed")-values(large,"delayed"))
    if en:
        delta = {k:score.paired(v) for k,v in contrasts.items()}
    else:
        delta = score_search.intervals(contrasts,blocks)
    report["answer_vs_large"] = {m:{a:v for (name,a),v in delta.items() if m==name}
                                  for m in b.MODELS[:-1]}
    b.save(path/"transitions.json",report)
    return report


if __name__=="__main__":
    for directory in (ROOT,DEST):
        if (directory/"scores.json").exists():
            print(json.dumps(study(directory),ensure_ascii=False,indent=2))
