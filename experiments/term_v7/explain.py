"""Post-hoc descriptive analysis only. Does not select models or change the launch rule."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
import numpy as np
from .score import ROOT,source,public,MODELS,score


def compare(rows,truth,inputs):
    # Fixed denominators. Paired resampling keeps both contexts and both methods together.
    groups = defaultdict(list)
    swaps = Counter()
    union = Counter()
    events = Counter()
    for rec,v in zip(rows,inputs,strict=True):
        if rec["id"]!=v["id"]:
            raise ValueError("Wrong pairing")
        y = truth[rec["id"]]
        d,g = rec["direct"],rec["gloss"]
        groups[v["lemma"]].append((y,d,g))
        def category(a):
            if a=="invalid":
                return "format"
            if a=="2":
                return "unknown"
            return "right" if a==y else "wrong"
        swaps[category(d)+"_to_"+category(g)]+=1
        for arm,q in (("direct",d),("gloss",g)):
            union[arm+"_"+category(q)]+=1
        if d in ("0","1") and g in ("0","1"):
            events["both_decisive"]+=1
            events["direct_right"]+=int(d==y)
            events["gloss_right"]+=int(g==y)
    x = []
    for lemma in sorted(groups):
        block = groups[lemma]
        x.append([sum(int(z==y) for z,d,g in block) for y in "01"]+
                 [sum(int(g==y)-int(d==y) for z,d,g in block if z==y) for y in "01"])
    arr = np.asarray(x)
    rng = np.random.default_rng(42)
    def gain(s):
        return 50*(s[...,2]/s[...,0]+s[...,3]/s[...,1])
    draws = np.concatenate([gain(arr[rng.integers(len(arr),size=(1000,len(arr)))].sum(1)) for _ in range(50)])
    return dict(transitions=swaps,counts=union,both=events,
                delta=float(gain(arr.sum(0))),descriptive_ci95=np.quantile(draws,[.025,.975]).tolist())


def main():
    inputs = public()
    truth = {r["id"]:{"T":"1","F":"0"}[r["tag"]] for r in source("gold")}
    path = ROOT/"scores.json"
    frozen = json.loads(path.read_bytes()) if path.exists() else None
    results = {}
    for m in MODELS:
        if not (ROOT/m/"verified.json").exists():
            continue
        data = (ROOT/m/"answers.json").read_bytes()
        seal = json.loads((ROOT/m/"verified.json").read_bytes())
        if seal["answers"]!=sha256(data).hexdigest():
            raise ValueError("Broken seal")
        r = json.loads(data)
        out = compare(r["predictions"],truth,inputs)
        if frozen and (frozen["models"][m]["seal"]!=seal
                       or frozen["models"][m]["metrics"]!=score(m,r,truth,inputs)):
            raise ValueError("Different official result")
        results[m] = out
        print(m,out)
    if frozen:
        from experiments.term_v2.run import save
        if len(results)!=len(MODELS):
            raise ValueError("Missing models")
        save(ROOT/"shifts.json",dict(source=sha256(path.read_bytes()).hexdigest(),models=results))


if __name__=="__main__":
    main()
