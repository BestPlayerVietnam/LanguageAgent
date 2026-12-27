"""Model-free audit of actual prompt tokens, logical paths and physical charges."""
from collections import Counter
import gzip
import json
from . import policy,search
from .data import PUBLIC,ROOT,b
from .russian_data import DEST,INPUT
from .policy import api


def verify_match(early,delayed,shuffled,blind):
    if len(early)!=len(delayed) or Counter(early)!=Counter(shuffled):
        raise ValueError("Observation length or word inventory")
    gap = len(early)-len(blind)
    if gap<=0:
        raise ValueError("No inserted text")
    # Removing a block of 'gap' identical tokens must give the empty-slot
    # prompt, with the same insertion site in both unmasked variants.
    for i in range(len(blind)+1):
        if (delayed[i:i+1]*gap==delayed[i:i+gap] and
            all(p[:i]+p[i+gap:]==blind for p in (early,delayed,shuffled))):
            return gap
    raise ValueError("No common observation slot")


def audit(path,m):
    english = path==ROOT
    pub = json.loads(gzip.decompress((PUBLIC if english else INPUT).read_bytes()))
    qs = pub if english else pub["questions"]
    p = path/m
    raw = b.read(p/"answers.json")
    if (b.read(p/"verified.json")["answers"]!=b.sha(p/"answers.json") or
        raw["batches"]!=api.digest([b.sha(f) for f in sorted((p/"tape").glob("*.json.gz"))])):
        raise ValueError("Modified tape")
    records = [r for batch in api.Tape(p/"tape").loaded.values() for r in batch]
    if any(r["locked"]!=api.digest([r["q"],r["prompt"],r["ids"],r["text"],r["finish"]])
           or ("ids" in r["q"] and r["q"]["ids"]!=r["prompt"]) for r in records):
        raise ValueError("Invalid request")
    data = raw["predictions"]
    n = len(qs)
    # All questions must be distinct here. Batches do not cross stage boundaries.
    offset = int(english)*n
    acts = {a:records[offset+i*n:offset+(i+1)*n] for i,a in enumerate(search.QUERIES)}
    if any(len(v)!=n for v in acts.values()):
        raise ValueError("Incomplete stages")
    readers = {api.digest(z["q"]):z for z in records[offset+4*n:]}
    if len(readers)!=len(records)-offset-4*n:
        raise ValueError("Unexpected reader repetition")
    observed = set()
    gaps = []
    def add(budget,z):
        budget["calls"] += 1
        budget["inputs"] += len(z["prompt"])
        budget["outputs"] += len(z["ids"])
    costs = {a:Counter() for a in ((*policy.POLICIES,"unlimited") if english else search.ARMS)}
    for k,(r,x) in enumerate(zip(qs,data,strict=True)):
        if r["id"]!=x["id"] or (english and (records[k]["q"]!=policy.first(r)
                                          or int(records[k]["text"])!=x["first"])):
            raise ValueError("Bad first step")
        act = {a:items[k] for a,items in acts.items()}
        gaps.append(verify_match(**{a:z["prompt"] for a,z in act.items()}))
        for a,z in act.items():
            value = z["text"] if api.valid(z["q"],z) else ""
            if value!=(str(x["actions"][a]) if english else x["queries"][a]):
                raise ValueError("Action not replayed")
        for a,budget in costs.items():
            if english and a!="unlimited":
                add(budget,records[k])
            if a in act or a=="surface":
                add(budget,act["early" if a=="surface" else a])
            if a=="unlimited":
                query = policy.reader(r,range(10))
            else:
                j = x["actions"][a]
                if j is None:
                    if x["answers"][a]:
                        raise ValueError("Imputed answer")
                    continue
                ids = x["first"],j
                query = policy.reader(r,ids) if english else search.reader(r,pub["pool"],ids)
            ref = api.digest(query)
            observed.add(ref)
            z = readers[ref]
            add(budget,z)
            if (z["text"] if api.valid(query,z) else "")!=x["answers"][a]:
                raise ValueError("Reader mismatch")
    if observed!=set(readers):
        raise ValueError("Unused records")
    return dict(model=m,physical=len(records),matched=len(gaps),min_gap=min(gaps),max_gap=max(gaps),
                logical=costs,invalid=sum(not api.valid(z["q"],z) for z in records))


if __name__=="__main__":
    for p in (ROOT,DEST):
        for m in b.MODELS:
            if (p/m/"verified.json").is_file():
                report = audit(p,m)
                b.save(p/m/"audit.json",report)
                print(p.name,m,report["physical"],report["invalid"],flush=True)
