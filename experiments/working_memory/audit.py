"""Independent token audit for archived P17 batches. CPU only, never inspect labels."""
from collections import Counter
import os
from pathlib import Path
import sys
from .run import ROOT,QUESTIONS,b,api,data,policy,search,check_registration,BLOCK,REG


def inspect_slots(render,v):
    if v is None:
        return
    x,y = v
    h0,h1 = render.labels
    nl = render.sep
    f = render.block(v,"full")
    flat = render.block(v,"unlabelled")
    if len(f)!=len(flat) or f[:len(h0)]!=h0:
        raise ValueError("Block shape")
    i = len(h0)+len(nl)
    j = i+len(x)+len(nl)
    k = j+len(h1)+len(nl)
    if f[i:i+len(x)]!=x or f[k:k+len(y)]!=y or f[j:j+len(h1)]!=h1:
        raise ValueError("Shifted payload")
    # Change just the two labels, leaving both values and all boundaries in place.
    alt = f.copy()
    alt[:len(h0)] = [render.pad]*len(h0)
    alt[j:j+len(h1)] = [render.pad]*len(h1)
    if flat!=alt:
        raise ValueError("Label control differs outside labels")
    for a,lo,values in (("object",k,y),("goal",i,x)):
        alt = f.copy()
        alt[lo:lo+len(values)] = [render.hidden]*len(values)
        if alt!=render.block(v,a):
            raise ValueError("Address intervention")


def addresses(records,usage):
    # When a record is absent, the fixed and adaptive calls legitimately
    # receive identical tokens. Preserve both observations under their stages.
    order = ("search","fixed","direct","notes","writer","adaptive","reader")
    stages = (s for s in order for _ in range(usage[s]["logical"]))
    by_key = {}
    for stage,z in zip(stages,records,strict=True):
        key = (stage,api.digest(z["q"]))
        if key in by_key:
            raise ValueError("Unexpected duplicate within stage")
        by_key[key] = z
    return by_key


def check_block(path,qs,pool,tok):
    stamp = b.read(path/"checked.json")
    if stamp["registration"]!=b.sha(REG) or stamp["sha"]!=b.sha(path/"result.json"):
        raise ValueError("Invalid checkpoint")
    res = b.read(path/"result.json")
    ledger = api.Tape(path/"tape")
    records = [r for part in ledger.loaded.values() for r in part]
    if res["batches"]!=api.digest([b.sha(f) for f in sorted((path/"tape").glob("*.json.gz"))]):
        raise ValueError("Tape changed")
    by_key = addresses(records,res["usage"])
    for z in records:
        q = z["q"]
        if (z["locked"]!=api.digest([q,z["prompt"],z["ids"],z["text"],z["finish"]])
            or ("ids" in q and q["ids"]!=z["prompt"])):
            raise ValueError("Corrupt tape")

    used = set()
    def pull(q,stage):
        ref = (stage,api.digest(q))
        z = by_key[ref]
        used.add(ref)
        return (z["text"] if api.valid(q,z) else ""),Counter(
            calls=1,prompt=len(z["prompt"]),output=len(z["ids"]),invalid=int(not api.valid(q,z)))
    renderer = policy.Renderer(tok)
    budgets = {a:Counter() for a in policy.ARMS}
    totals = Counter(physical=len(records),invalid=sum(not api.valid(z["q"],z) for z in records))
    for r,o in zip(qs,res["predictions"],strict=True):
        i,j = o["first"],o["second"]
        q = search.plans(r,pool[i],tok)["early"]
        query,cost = pull(q,"search")
        if query!=o["query"] or r["id"]!=o["id"]:
            raise ValueError("Unexpected query")
        for a in budgets:
            budgets[a].update(cost)
        if j is None:
            continue
        direct = search.reader(r,pool,(i,j))
        body = direct["messages"][1]["content"]
        draft,dc = pull(direct,"direct")
        note,nc = pull(api.task(policy.NOTES,body),"notes")
        record,wc = pull(api.task(policy.WRITER,body,policy.GRAMMAR),"writer")
        if (o["answers"]["direct"],o["notes"],o["record"])!=(draft,note,record):
            raise ValueError("Writer attribution")
        budgets["direct"].update(dc)
        v = renderer.encode_record(record)
        inspect_slots(renderer,v)
        if (v is not None)!=o["usable"]:
            raise ValueError("Record quality")
        totals["active"] += 1
        totals["matched"] += int(v is not None)
        totals["notes_missing"] += int(not note or len(renderer.enc(note))>policy.SIZE)
        totals["draft_missing"] += int(not draft or len(renderer.enc(draft))>policy.SIZE)
        prompts = renderer.readers(body,v,note,draft)
        if len(set(len(z["ids"]) for z in prompts.values()))!=1:
            raise ValueError("Different context budgets")
        costs = {}
        for a,q in prompts.items():
            text,rc = pull(q,"reader")
            if o["answers"][a]!=text:
                raise ValueError("Reader attribution")
            costs[a] = rc
            budgets[a].update({"notes":nc,"retry":dc}.get(a,wc))
            budgets[a].update(rc)
        pre = renderer.before(body)
        post = renderer.message(body,renderer.block(v,"full"),True)
        if len(pre["ids"])!=len(post["ids"]):
            raise ValueError("Routing decision position")
        for a,q in (("fixed",pre),("adaptive",post)):
            choice,route = pull(q,a)
            if int(choice)!=o["route"][a]:
                raise ValueError("Policy attribution")
            budgets[a].update(wc)
            budgets[a].update(route)
            budgets[a].update(costs[("object","goal")[int(choice)]])
    if set(by_key)!=used:
        raise ValueError("Unaccounted model responses")
    return dict(checkpoint=stamp["sha"],budgets=budgets,totals=totals)


def audit(name,pool,tok):
    p = ROOT/name
    qs = b.read(QUESTIONS)
    parts = []
    for start in range(0,len(qs),BLOCK):
        path = p/"parts"/f"{start:04d}"
        if not (path/"checked.json").is_file():
            break
        out = path/"audit-v2.json"
        if not out.exists():
            b.save(out,check_block(path,qs[start:start+BLOCK],pool,tok))
        d = b.read(out)
        if d["checkpoint"]!=b.sha(path/"result.json"):
            raise ValueError("Audit mismatch")
        parts.append(d)
    totals = sum([Counter(x["totals"]) for x in parts],Counter())
    budgets = {a:sum([Counter(x["budgets"][a]) for x in parts],Counter()) for a in policy.ARMS}
    print(name,len(parts),dict(totals),flush=True)
    if (p/"verified.json").exists() and len(parts)==len(range(0,len(qs),BLOCK)):
        b.save(p/"audit.json",dict(totals=totals,budgets=budgets,code=b.sha(Path(__file__)),
               answers=b.sha(p/"answers.json"),checkpoints=[z["checkpoint"] for z in parts]))


def main():
    from transformers import AutoTokenizer
    check_registration()
    public = data.index()
    for name in sys.argv[1:] or b.MODELS:
        if name not in b.MODELS:
            raise ValueError("Unregistered model")
        p = ROOT/name/"parts"
        if not p.exists() or not (p/"0000"/"checked.json").exists():
            continue
        tok = AutoTokenizer.from_pretrained(Path(os.environ["LA_MODELS"])/name,
                                             local_files_only=True,trust_remote_code=False)
        audit(name,public["pool"],tok)


if __name__=="__main__":
    main()
