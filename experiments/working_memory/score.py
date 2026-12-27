"""Local-only analysis. Require five sealed profiles, verify queries, then open the key."""
from pathlib import Path
import numpy as np
from experiments.active_reading.score_search import component_ids,evaluate
from . import data,policy
from .data import ROOT,KEY,QUESTIONS,b,ru
from .run import REG,QUEST_SHA,BLOCK

KEY_SHA = "ca53bbc73151476c94dfaf161ec57550503b722c83569ed09db15a703d6b0f01"
MAIN = ("unlabelled","notes","retry","direct")
ROUTE = ("fixed","object","goal")
CONTRASTS = [("full",a) for a in MAIN+("hidden","silent","goal","object")]
CONTRASTS += [("adaptive",a) for a in ROUTE]
CONTRASTS += [("retry","direct"),("notes","retry"),("silent","direct"),
              ("goal","hidden"),("object","hidden"),("unlabelled","silent")]
METRICS = ("em","f1","bridge")
DRAWS = 50000


def verify_row(r,q,index):
    i = index.search(q["question"])
    j = index.search(r["query"],i) if ru.wordlist(r["query"]) else None
    if (r["id"]!=q["id"] or r["first"]!=i or r["second"]!=j or
        set(r["answers"])!=set(policy.ARMS)):
        raise ValueError("Invalid retrieval path")
    out = r["answers"]
    if j is None:
        if any(out.values()) or r["route"] or r["usable"]:
            raise ValueError("Outcome imputed after failed search")
        return
    if r["usable"] and policy.split_record(r["record"]) is None:
        raise ValueError("Cannot parse a supposedly valid record")
    if set(r["route"])!={"fixed","adaptive"}:
        raise ValueError("Missing address")
    for mode,choice in r["route"].items():
        if choice not in (0,1) or out[mode]!=out[("object","goal")[choice]]:
            raise ValueError("Uncommitted address")
    if not r["usable"] and len({out[a] for a in ("silent","full","hidden","goal","object","unlabelled")})!=1:
        raise ValueError("Inconsistent fallback")


def verify_profile(m,questions,index):
    p = ROOT/m
    stamp = b.sha(REG)
    if b.read(p/"verified.json")!=dict(answers=b.sha(p/"answers.json"),runtime=b.sha(p/"runtime.json"),
                                       registration=stamp):
        raise ValueError("Broken seal")
    raw = b.read(p/"answers.json")
    if raw["model"]!=m or raw["registration"]!=stamp or b.read(p/"runtime.json")["registration"]!=stamp:
        raise ValueError("Unexpected model or registration")
    for r,q in zip(raw["predictions"],questions,strict=True):
        verify_row(r,q,index)
    totals = {}
    for start,c in zip(range(0,len(questions),BLOCK),raw["checks"],strict=True):
        group = raw["predictions"][start:start+BLOCK]
        if (c["start"]!=start or c["count"]!=len(group) or c["registration"]!=stamp or
            c["received"]!=sum(x["second"] is not None for x in group) or
            c["usable"]!=sum(x["usable"] for x in group) or
            len(set(c["reader_tokens"].values()))!=1 or
            c["usage"]["adaptive"]["prompt"]!=c["usage"]["fixed"]["prompt"]):
            raise ValueError("Checkpoint mismatch")
        for stage,entry in c["usage"].items():
            total = totals.setdefault(stage,{k:0 for k in entry})
            for k,n in entry.items():
                total[k]+=n
    return raw["predictions"],totals


def arrays(rows,gold):
    out = {}
    for arm in policy.ARMS:
        obs = []
        for r,y in zip(rows,gold,strict=True):
            answer = r["answers"][arm]
            em,f1 = evaluate(answer,y["answer"])
            bridge = float(not em and ru.wordlist(answer)==ru.wordlist(y["bridge"]))
            obs.append((em,f1,bridge))
        out[arm] = dict(zip(METRICS,np.asarray(obs).T,strict=True))
    return out


def describe(rows,gold,frame):
    usable = np.array([x["usable"] for x in rows],bool)
    retrieved = np.array([x["second"] is not None for x in rows],bool)
    both = np.array([{x["first"],x["second"]}==set(y["pair"]) for x,y in zip(rows,gold,strict=True)])
    changed = np.array([x["route"].get("fixed")!=x["route"].get("adaptive") for x in rows])
    subsets = dict(all=np.ones(len(rows),bool),valid=usable,pair=both,other=~both)
    address = {a:sum(x["route"].get(a)==1 for x in rows) for a in ("fixed","adaptive")}
    stats = {}
    for name,keep in subsets.items():
        stats[name] = dict(n=int(keep.sum()),arms={},changes={})
        for arm,values in frame.items():
            stats[name]["arms"][arm] = dict(correct=int(values["em"][keep].sum()),
                bridge=int(values["bridge"][keep].sum()),
                empty=sum(not rows[i]["answers"][arm].strip() for i in np.flatnonzero(keep)))
        for a,c in CONTRASTS:
            diff = (frame[a]["em"]-frame[c]["em"])[keep]
            stats[name]["changes"][a+"-"+c] = dict(wins=int((diff>0).sum()),losses=int((diff<0).sum()))
    return dict(retrieved=int(retrieved.sum()),changed=int(changed.sum()),goal=address,subsets=stats)


def paired(deltas,blocks,draws=DRAWS):
    """Shared group resampling across all arms and models, ratios weighted by questions."""
    sizes = np.bincount(blocks)
    mat = np.stack(list(deltas.values()),axis=1)
    if len(blocks)!=len(mat) or len(sizes)<2 or draws%500:
        raise ValueError("Bad bootstrap layout")
    grouped = np.zeros((len(sizes),mat.shape[1]))
    np.add.at(grouped,blocks,mat)
    rng = np.random.default_rng(42)
    samples = np.empty((draws,mat.shape[1]))
    for off in range(0,draws,500):
        take = rng.integers(len(sizes),size=(500,len(sizes)))
        cnt = np.zeros((500,len(sizes)))
        np.add.at(cnt,(np.arange(500)[:,None],take),1.)
        samples[off:off+500] = (cnt@grouped)/(cnt@sizes)[:,None]
    levels = (1,len(MAIN),len(ROUTE))
    probs = [p for n in levels for p in (.025/n,1-.025/n)]
    ci = 100*np.quantile(samples,probs,axis=0)
    mean = mat.mean(axis=0)*100
    out = {}
    for i,(m,a,c,k) in enumerate(deltas):
        v = dict(delta=float(mean[i]),ci95=ci[:2,i].tolist())
        if m=="small" and k=="em":
            if a=="full" and c in MAIN:
                v.update(family=len(MAIN),simultaneous95=ci[2:4,i].tolist())
            elif a=="adaptive" and c in ROUTE:
                v.update(family=len(ROUTE),simultaneous95=ci[4:,i].tolist())
        out.setdefault(m,{}).setdefault(a+"-"+c,{})[k] = v
    return out


def report(rows,gold):
    frames = {m:arrays(x,gold) for m,x in rows.items()}
    desc = {m:describe(x,gold,frames[m]) for m,x in rows.items()}
    frames["small"] = {a:{k:np.mean([frames[m][a][k] for m in b.MODELS[:-1]],axis=0)
                          for k in METRICS} for a in policy.ARMS}
    means = {m:{a:{k:float(100*v.mean()) for k,v in values.items()}
                  for a,values in frame.items()} for m,frame in frames.items()}
    deltas = {(m,a,c,k):frame[a][k]-frame[c][k] for m,frame in frames.items()
              for a,c in CONTRASTS for k in (METRICS if m=="small" else ("em",))}
    large = b.MODELS[-1]
    for m in (*b.MODELS[:-1],"small"):
        for ref in ("full","direct"):
            deltas[m+"_vs_large","full",ref,"em"] = frames[m]["full"]["em"]-frames[large][ref]["em"]
    blocks = component_ids([g["pair"] for g in gold])
    return dict(n=len(gold),blocks=len(set(blocks)),scores=means,counts=desc,
                effects=paired(deltas,blocks),draws=DRAWS,seed=42)


def main():
    reg = b.read(REG)
    if (ROOT/"executor.json").exists():
        change = b.read(ROOT/"executor.json")
        k = "experiments/working_memory/run.py"
        if (change["parent"]!=b.sha(REG) or change["file"]!=k or
            change["original"]!=reg["scripts"][k] or change["revised"]!=b.sha(Path(k))):
            raise ValueError("Incorrect executor amendment")
        reg["scripts"][k] = change["revised"]
    if (reg["questions"]!=QUEST_SHA or b.sha(QUESTIONS)!=QUEST_SHA or reg["index"]!=data.INDEX_SHA
        or reg["models"]!=list(b.MODELS) or reg["arms"]!=list(policy.ARMS) or
        any(b.sha(Path(p))!=v for p,v in reg["scripts"].items())):
        raise ValueError("Frozen experiment changed")
    if not all((ROOT/m/"verified.json").is_file() for m in b.MODELS):
        raise RuntimeError("Wait for all five models")
    public = data.index()
    idx = policy.search.Index(public["pool"],public["forms"])
    qs = b.read(QUESTIONS)
    rows,usage = {},{}
    for m in b.MODELS:
        rows[m],usage[m] = verify_profile(m,qs,idx)
    if b.sha(KEY)!=KEY_SHA:
        raise ValueError("Invalid scoring key")
    clean,expected = data.build()
    if qs!=clean or expected!=b.read(KEY):
        raise ValueError("Source mismatch")
    result = report(rows,[expected[x["id"]] for x in qs])
    result.update(registration=b.sha(REG),sources={m:b.sha(ROOT/m/"answers.json") for m in b.MODELS},
                  scorer=b.sha(Path(__file__)),usage=usage)
    b.save(ROOT/"scores.json",result)
    for m,f in result["scores"].items():
        print(m," ".join(f"{a}={v['em']:.2f}" for a,v in f.items()))
    return result


if __name__=="__main__":
    main()
