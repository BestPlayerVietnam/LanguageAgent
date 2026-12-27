"""Local scoring. No model calls, no postprocessing of incomplete responses."""
from collections import Counter
import gzip
import json
import re
import string
from pathlib import Path
import numpy as np
from .data import ROOT,PUBLIC,KEY,b
from .policy import POLICIES,lexical

KEY_SHA = "0b862172a37768bbe0debd2c5809fe8744411a642266fd3ed2af1d1146c20733"
ARMS = POLICIES+("unlimited",)


def normalize(s):
    s = s.lower().translate(str.maketrans("","",string.punctuation))
    return " ".join(re.sub(r"\b(?:a|an|the)\b"," ",s).split())


def metrics(s,ref):
    if not s.strip():
        return (0.,0.)
    a,b0 = map(normalize,(s,ref))
    if a!=b0 and {a,b0}&{"yes","no","noanswer"}:
        return (0.,0.)
    x,y = a.split(),b0.split()
    hits = sum((Counter(x)&Counter(y)).values())
    return float(a==b0),2.*hits/(len(x)+len(y)) if hits else 0.


def verified(m,rows,reg):
    p = ROOT/m
    summary = b.read(p/"verified.json")
    if summary!=dict(answers=b.sha(p/"answers.json"),runtime=b.sha(p/"runtime.json"),
                    registration=b.sha(ROOT/"registration.json")):
        raise ValueError("Broken seal")
    raw = b.read(p/"answers.json")
    if raw["registration"]!=summary["registration"] or raw["model"]!=m:
        raise ValueError("Crossed registration or model")
    u = raw["usage"]
    if len({u[a]["input"] for a in ("early","shuffled","delayed")})!=1:
        raise ValueError("Unmatched lengths")
    for x,r in zip(raw["predictions"],rows,strict=True):
        i = x["first"]
        if x["id"]!=r["id"] or i not in range(10) or x["actions"]["lexical"]!=lexical(r,i):
            raise ValueError("Bad evidence path")
        if set(x["actions"])!=set(POLICIES) or set(x["answers"])!=set(ARMS):
            raise ValueError("Missing or unexpected arm")
        shared = {}
        for arm,j in x["actions"].items():
            if i==j or j not in range(10) or shared.setdefault(j,x["answers"][arm])!=x["answers"][arm]:
                raise ValueError("Broken common reader")
    return raw


def paired(delta):
    delta = np.asarray(delta,float)
    rng = np.random.default_rng(42)
    draws = np.concatenate([delta[rng.integers(len(delta),size=(1000,len(delta)))].mean(axis=1)
                            for _ in range(50)])
    return [float(100*v) for v in [delta.mean(),*np.quantile(draws,[.025,.975])]]


def measure(outputs,key,kind):
    rows = [r for r in outputs if key[r["id"]]["kind"]==kind]
    gold = [key[r["id"]] for r in rows]
    first = np.array([x["first"] in g["pair"] for x,g in zip(rows,gold,strict=True)])
    arrays = {}
    counts = dict(n=len(rows),first=int(first.sum()),changes={})
    for arm in ARMS:
        em,f1 = zip(*(metrics(r["answers"][arm],g["answer"])
                      for r,g in zip(rows,gold,strict=True)))
        arrays[arm] = dict(em=np.array(em),f1=np.array(f1))
        if arm=="unlimited":
            continue
        good = np.array([set([r["first"],r["actions"][arm]])==set(g["pair"])
                         for r,g in zip(rows,gold,strict=True)])
        arrays[arm]["pair"] = good.astype(float)
        changes = sum(r["actions"]["early"]!=r["actions"][arm] for r in rows)
        ref = arrays["early"]["pair"].astype(bool)
        counts["changes"][arm] = dict(changed=changes,wins=int((ref&~good).sum()),
            losses=int((good&~ref).sum()),second_if_first=[int(good.sum()),int(first.sum())])
    return arrays,counts


def avg(frames):
    return {a:{k:np.mean([f[a][k] for f in frames],axis=0) for k in frame} for a,frame in frames[0].items()}


def report(raw,key):
    result = {"usage":{m:x["usage"] for m,x in raw.items()}}
    for kind in ("bridge","comparison"):
        frames,counts = {},{}
        for m,o in raw.items():
            frames[m],counts[m] = measure(o["predictions"],key,kind)
        if all(m in frames for m in b.MODELS[:-1]):
            frames["small"] = avg([frames[m] for m in b.MODELS[:-1]])
        stats = {m:{a:{k:float(100*z.mean()) for k,z in arm.items()} for a,arm in frame.items()}
                 for m,frame in frames.items()}
        effects = {m:{a:{k:paired(frame["early"][k]-z) for k,z in arm.items()}
                      for a,arm in frame.items() if a!="early"} for m,frame in frames.items()}
        if "small" in frames and b.MODELS[-1] in frames:
            effects["small_vs_large"] = {a:{k:paired(frames["small"]["early"][k]-z)
                for k,z in frames[b.MODELS[-1]][a].items()} for a in ("early","delayed","unlimited")}
        result[kind] = dict(scores=stats,effects=effects,counts=counts)
    return result


def main():
    reg = b.read(ROOT/"registration.json")
    if reg["inputs"]!=b.sha(PUBLIC) or reg["models"]!=list(b.MODELS):
        raise ValueError("Wrong registration")
    for f,d in reg["scripts"].items():
        if b.sha(Path(f))!=d:
            raise ValueError("Source mismatch "+f)
    rows = json.loads(gzip.decompress(PUBLIC.read_bytes()))
    raw = {m:verified(m,rows,reg) for m in b.MODELS if (ROOT/m/"verified.json").exists()}
    if not raw or b.sha(KEY)!=KEY_SHA:
        raise ValueError("No results or unexpected key")
    key = b.read(KEY)
    if {r["id"] for r in rows}!=set(key) or len(key)!=len(rows):
        raise ValueError("Wrong references")
    results = report(raw,key)
    results["registration"] = b.sha(ROOT/"registration.json")
    results["sources"] = {m:b.sha(ROOT/m/"answers.json") for m in raw}
    results["scorer"] = b.sha(Path(__file__))
    if len(raw)==len(b.MODELS):
        b.save(ROOT/"scores.json",results)
    for k in ("bridge","comparison"):
        for m,s in results[k]["scores"].items():
            print(k,m,[(a,round(x.get("pair",-1),1),round(x["em"],1),round(x["f1"],1)) for a,x in s.items()])
    return results


if __name__=="__main__":
    main()
