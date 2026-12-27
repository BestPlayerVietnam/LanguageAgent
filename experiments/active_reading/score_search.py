"""Verify every lookup locally, then join with the MultiQ key and bootstrap clusters."""
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
from .russian_data import DEST,INPUT,KEY,wordlist
from .search import ARMS,QUERIES,Index,api
from .score import avg

b = api.b
EXPECTED_KEY = "0a6b06df509142133255522df5b7af538ba7b9bee92d2b6c80269d9e4bc4814a"


def evaluate(pred,ref):
    a,c = map(wordlist,(pred,ref))
    if not a:
        return 0.,0.
    common = sum((Counter(a)&Counter(c)).values())
    return float(a==c),2.*common/(len(a)+len(c))


def component_ids(pairs):
    parent = list(range(len(pairs)))
    def find(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i,pair in enumerate(pairs):
        for d in pair:
            j = seen.setdefault(d,i)
            parent[find(j)] = find(i)
    return np.unique([find(i) for i in range(len(pairs))],return_inverse=True)[1]


def intervals(deltas,blocks):
    names = list(deltas)
    a = np.array([deltas[k] for k in names],float).T
    sizes = np.bincount(blocks)
    grouped = np.zeros((len(sizes),a.shape[1]))
    np.add.at(grouped,blocks,a)
    draws = []
    rng = np.random.default_rng(42)
    for _ in range(50):
        draw = rng.integers(len(sizes),size=(1000,len(sizes)))
        counts = np.zeros((1000,len(sizes)),float)
        np.add.at(counts,(np.arange(1000)[:,None],draw),1.)
        draws.append((counts@grouped)/(counts@sizes)[:,None])
    ci = np.quantile(np.concatenate(draws),[.025,.975],axis=0)
    return {name:[float(100*v) for v in (a[:,k].mean(),*ci[:,k])] for k,name in enumerate(names)}


def verify(m,pub,index,surface):
    p = DEST/m
    stamp = b.sha(DEST/"registration.json")
    if b.read(p/"verified.json")!=dict(answers=b.sha(p/"answers.json"),runtime=b.sha(p/"runtime.json"),
                                       registration=stamp):
        raise ValueError("Broken seal")
    raw = b.read(p/"answers.json")
    if raw["registration"]!=stamp or raw["model"]!=m:
        raise ValueError("Crossed registration or model")
    u = raw["usage"]
    if len({u[a]["input"] for a in ("early","shuffled","delayed")})!=1:
        raise ValueError("Bad prompt lengths")
    for x,r in zip(raw["predictions"],pub["questions"],strict=True):
        i = index.search(r["question"])
        if x["id"]!=r["id"] or x["first"]!=i or set(x["queries"])!=set(QUERIES):
            raise ValueError("Invalid first action")
        expected = {"single":index.search(r["question"],i),
                    "concat":index.search(r["question"]+" "+pub["pool"][i],i)}
        for arm in (*QUERIES,"surface"):
            query = x["queries"]["early" if arm=="surface" else arm]
            searcher = surface if arm=="surface" else index
            expected[arm] = searcher.search(query,i) if wordlist(query) else None
        if expected!=x["actions"] or set(x["answers"])!=set(ARMS):
            raise ValueError("Non-reproducible query")
        shared = {None:""}
        for arm,j in expected.items():
            if j==i or shared.setdefault(j,x["answers"][arm])!=x["answers"][arm]:
                raise ValueError("Bad pair replay")
    return raw


def measure(outputs,golds):
    arrays,diag = {},{}
    for a in ARMS:
        em,f1 = zip(*(evaluate(r["answers"][a],g["answer"])
                      for r,g in zip(outputs,golds,strict=True)))
        pair = [set((r["first"],r["actions"][a]))==set(g["pair"])
                for r,g in zip(outputs,golds,strict=True)]
        arrays[a] = dict(em=np.array(em),f1=np.array(f1),pair=np.asarray(pair,float))
        diag[a] = dict(changed=sum(r["actions"]["early"]!=r["actions"][a] for r in outputs),
                       missing=sum(r["actions"][a] is None for r in outputs))
        for metric in ("em","pair"):
            delta = arrays["early"][metric]-arrays[a][metric]
            diag[a][metric] = [int((delta>0).sum()),int((delta<0).sum())]
    return arrays,diag


def main():
    reg = b.read(DEST/"registration.json")
    if reg["inputs"]!=b.sha(INPUT) or reg["models"]!=list(b.MODELS):
        raise ValueError("Wrong registration")
    for f,d in reg["scripts"].items():
        if b.sha(Path(f))!=d:
            raise ValueError("Source mismatch "+f)
    pub = json.loads(gzip.decompress(INPUT.read_bytes()))
    index = Index(pub["pool"],pub["forms"])
    surface = Index(pub["pool"],{})
    raw = {m:verify(m,pub,index,surface) for m in b.MODELS if (DEST/m/"verified.json").exists()}
    if not raw or b.sha(KEY)!=EXPECTED_KEY:
        raise ValueError("Missing models or wrong key")
    key = b.read(KEY)
    golds = [key[q["id"]] for q in pub["questions"]]
    blocks = component_ids([g["pair"] for g in golds])
    first = [index.search(q["question"]) for q in pub["questions"]]
    frames,diag = {},{}
    for m,o in raw.items():
        frames[m],diag[m] = measure(o["predictions"],golds)
    if all(m in frames for m in b.MODELS[:-1]):
        frames["small"] = avg([frames[m] for m in b.MODELS[:-1]])
    means = {m:{a:{k:float(100*z.mean()) for k,z in arm.items()} for a,arm in frame.items()}
             for m,frame in frames.items()}
    delta = {(m,a,k):frame["early"][k]-z for m,frame in frames.items()
             for a,arm in frame.items() if a!="early" for k,z in arm.items()}
    if "small" in frames and b.MODELS[-1] in frames:
        for a in ARMS:
            for k,z in frames[b.MODELS[-1]][a].items():
                delta["small_vs_large",a,k] = frames["small"]["early"][k]-z
    effects = {}
    for (m,a,k),ci in intervals(delta,blocks).items():
        effects.setdefault(m,{}).setdefault(a,{})[k] = ci
    results = dict(n=len(golds),blocks=len(set(blocks)),scores=means,counts=diag,effects=effects,
        first=sum(j in g["pair"] for j,g in zip(first,golds,strict=True)),
        usage={m:o["usage"] for m,o in raw.items()},registration=b.sha(DEST/"registration.json"),
        sources={m:b.sha(DEST/m/"answers.json") for m in raw},scorer=b.sha(Path(__file__)))
    if len(raw)==len(b.MODELS):
        b.save(DEST/"scores.json",results)
    print("questions",len(golds),"blocks",results["blocks"],"first",results["first"])
    for m,s in means.items():
        print(m,[(a,round(x["pair"],1),round(x["em"],1),round(x["f1"],1)) for a,x in s.items()])
    return results


if __name__=="__main__":
    main()
