"""Local-only joined analysis. Never export the reference answers to the generator."""
from collections import Counter,defaultdict
from hashlib import sha256
from math import comb
import json
from pathlib import Path
import numpy as np
from .data import ROOT,PUBLIC,public,source

DRAWS = 50000
ALPHA = .05
FAMILY = 10
MODELS = ("Qwen3.5-2B","Qwen3.5-4B","Qwen3.5-9B","gemma-4-E4B-it","Qwen3.5-27B")


def exact(wins,losses):
    n = wins+losses
    return sum(comb(n,k) for k in range(wins,n+1))/(2**n)


def stats(blocks,seed=42):
    counts = Counter((y,a) for rows in blocks for y,a in rows)
    def row(batch):
        return [sum(int(y==t and a==t) for y,a in batch) for t in "01"]+[
                sum(y==t for y,a in batch) for t in "01"]
    x = np.asarray(list(map(row,blocks)),dtype=np.int32)
    if np.any(x[:,2:].sum(axis=0)==0):
        raise ValueError("Both classes required")
    def metric(m):
        return .5*(m[...,0]/m[...,2]+m[...,1]/m[...,3])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(DRAWS//1000):
        take = rng.integers(len(x),size=(1000,len(x)))
        sample = x[take].sum(axis=1)
        if (sample[:,2:]==0).any():
            raise ValueError("Degenerate resampling")
        draws.append(metric(sample))
    delta = np.concatenate(draws)
    lower = float(np.quantile(delta,ALPHA/FAMILY))
    wins = losses = mixed = 0
    for rows in blocks:
        if len(rows)!=2:
            raise ValueError("Bad lemma")
        if rows[0][0]==rows[1][0]:
            continue
        mixed += 1
        wins += int(all(y==a for y,a in rows))
        losses += int(all(a in "01" and a!=y for y,a in rows))
    p = exact(wins,losses)
    t = x.sum(axis=0).tolist()
    accuracy = (t[0]+t[1])/sum(t[2:])
    ret = dict(acc=accuracy,ba=float(metric(x.sum(axis=0))),specificity=t[0]/t[2],sensitivity=t[1]/t[3],
               counts={y:{a:counts[y,a] for a in ("0","1","2","invalid")} for y in "01"},
               majority=max(t[2:])/sum(t[2:]),lower=lower,ci95=np.quantile(delta,[.025,.975]).tolist(),
               mixed=mixed,wins=wins,losses=losses,other=mixed-wins-losses,exact_p=p,
               passes=bool(lower>.5 and p<ALPHA/FAMILY))
    return ret


def score(name,a,truth,inputs):
    if (name not in MODELS or a["model"]!=name or [r["id"] for r in a["predictions"]]!=
            [r["id"] for r in inputs] or len(inputs)!=572):
        raise ValueError("Wrong order, model or sample")
    result = {}
    for key in ("gloss","direct"):
        groups = defaultdict(list)
        for r,q in zip(inputs,a["predictions"],strict=True):
            pred = q[key]
            if pred not in ("0","1","2","invalid"):
                raise ValueError("Bad prediction")
            groups[r["lemma"]].append((truth[r["id"]],pred))
        result[key] = stats([groups[k] for k in sorted(groups)])
        if len(groups)!=286 or result[key]["mixed"]!=95:
            raise ValueError("Wrong cluster structure")
    return result


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    raw = public()
    if raw!=json.loads(PUBLIC.read_bytes()):
        raise ValueError("Different input")
    truth = {r["id"]:{"T":"1","F":"0"}[r["tag"]] for r in source("gold")}
    reg = json.loads((ROOT/"registration.json").read_bytes())
    if (reg["models"]!=list(MODELS) or reg["inputs"]!=sha(PUBLIC)
        or reg["plan"]!=sha(Path("docs/term-v7-critic.md"))
        or any(sha(Path(__file__).parent/p)!=sig for p,sig in reg["scripts"].items())):
        raise ValueError("Registration mismatch")
    rid = sha(ROOT/"registration.json")
    results = {}
    for name in MODELS:
        folder = ROOT/name
        if not (folder/"verified.json").exists():
            continue
        seal = json.loads((folder/"verified.json").read_bytes())
        if (seal["registration"]!=rid or seal["answers"]!=sha(folder/"answers.json")
                or seal["runtime"]!=sha(folder/"runtime.json")):
            raise ValueError("Changed transcript")
        a = json.loads((folder/"answers.json").read_bytes())
        if a["registration"]!=rid:
            raise ValueError("Mismatched transcript")
        results[name] = dict(metrics=score(name,a,truth,raw),seal=seal,usage=a["usage"],counts=a["counts"])
        print(name,json.dumps(results[name]["metrics"],sort_keys=True))
    if len(results)==len(MODELS):
        passed = all(d["metrics"]["gloss"]["passes"] for d in results.values())
        from experiments.term_v2.run import save
        save(ROOT/"scores.json",dict(models=results,registration=rid,allow=passed))
        print("ALL FIVE",passed)


if __name__=="__main__":
    main()
