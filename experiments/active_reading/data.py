"""Local acquisition. Only public.json.gz is copied to the inference host."""
from hashlib import sha256
import json
from pathlib import Path
import urllib.request
from experiments.term_v6 import bank as b

SOURCE = Path("runs/term-team/p15-source")
ROOT = SOURCE.parent/"p15-read"
PUBLIC = ROOT/"public.json.gz"
KEY = ROOT/"local-key.json"
BASE = ("https://datasets-server.huggingface.co/rows?dataset=hotpotqa%2Fhotpot_qa"
        "&config=distractor&split=train&offset={}&length=100")


def rank(*strings):
    return sha256(json.dumps(strings,ensure_ascii=False).encode()).hexdigest()


def acquire():
    rows = []
    SOURCE.mkdir(parents=True,exist_ok=True)
    for i in range(0,600,100):
        p = SOURCE/f"h{i}.json"
        if not p.exists():
            with urllib.request.urlopen(BASE.format(i),timeout=60) as f:
                raw = json.load(f)
            if [r["row_idx"] for r in raw["rows"]]!=list(range(i,i+100)):
                raise ValueError("Unexpected order")
            b.save(p,[r["row"] for r in raw["rows"]])
        rows.extend(b.read(p))
    if len(rows)!=600 or len({r["id"] for r in rows})!=600:
        raise ValueError("Unexpected cohort")
    return rows


def prepare(rows):
    # Eligibility uses only the public catalog, plus the published question stratum.
    pub,key = [],{}
    for kind,n in (("bridge",144),("comparison",48)):
        pool = [r for r in rows if r["type"]==kind and len(r["context"]["title"])==10
                and len(set(r["context"]["title"]))==10]
        if len(pool)<n:
            raise ValueError("Insufficient stratum")
        for r in sorted(pool,key=lambda r:rank("read-42",r["id"]))[:n]:
            uid = r["id"]
            c = r["context"]
            docs = sorted(zip(c["title"],c["sentences"],strict=True),key=lambda x:rank("titles-42",uid,x[0]))
            catalog = [dict(title=t,body="".join(s)) for t,s in docs]
            pub.append(dict(id=uid,question=r["question"],docs=catalog))
            gold = set(r["supporting_facts"]["title"])
            indices = [i for i,(t,s) in enumerate(docs) if t in gold]
            if len(indices)!=2 or len(gold)!=2:
                raise ValueError("Unresolved references")
            key[uid] = dict(answer=r["answer"],pair=indices,kind=kind)
    return sorted(pub,key=lambda r:rank("serve",r["id"])),key


if __name__=="__main__":
    pub,key = prepare(acquire())
    b.save(PUBLIC,pub)
    b.save(KEY,key)
    print(PUBLIC,PUBLIC.stat().st_size,b.sha(PUBLIC),b.sha(KEY))
