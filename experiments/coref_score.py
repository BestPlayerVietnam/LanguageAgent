"""Paired document-level analysis. Never invoked from a prediction task."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from .coref import ARMS, RADIUS, canonical, digest, split_document


def estimate(x):
    x = np.asarray(x,dtype=float)
    rng = np.random.default_rng(42)
    boot = rng.choice(x, size=(50000,len(x))).mean(axis=1)
    signs = np.array(list(itertools.product((-1,1),repeat=len(x))))
    loo=(x.sum()-x)/(len(x)-1)
    return dict(mean=x.mean(),ci=np.quantile(boot,[.025,.975]).tolist(),
                sign_p=float((np.abs(signs@x)>=abs(x.sum())-1e-9).mean()),
                leave_one=[min(loo),max(loo)],positive=int((x>0).sum()),negative=int((x<0).sum()))


def analyse(src,run,stage):
    records = []
    files = json.loads((run/"lock.json").read_bytes())["docs"]
    for name,info in files.items():
        raw = (src/(name+".json")).read_bytes()
        if digest(raw)!=info['sha256']:
            raise ValueError("Corpus changed")
        doc, ids = split_document(json.loads(raw.decode("utf-8-sig")))
        forms = [" ".join(doc.text[a:b].casefold().split()) for a,b in doc.spans]
        for target in info[stage]:
            folder=run/stage/name/str(target)
            result=json.loads((folder/"result.json").read_bytes())
            t=target-1
            gold={i+1 for i,c in enumerate(ids[:t]) if c==ids[t]}
            matches={i+1 for i,f in enumerate(forms[:t]) if f==forms[t]}
            stratum=("absent" if not matches else "mixed" if matches & gold and matches - gold
                     else "same" if matches & gold else "other")
            def hit(q):
                if not q:
                    return 0
                a,b=doc.spans[q-1]
                return int(any(a-RADIUS<=doc.spans[g-1][0] and doc.spans[g-1][1]<=b+RADIUS for g in gold))
            for arm in ARMS:
                row = result[arm]
                guess=row["answer"]
                records.append(dict(doc=name,target=target,arm=arm,new=int(not gold),form=stratum,
                    answer=guess,error=row["error"] or "",correct=int(guess in (gold or {0})),
                    first=row.get("first"),second=row.get("second"),hit1=hit(row.get("first")),
                    hit2=hit(row.get("second"))))
    table = {}
    pairs = {}
    per_doc = {}
    for arm in ARMS:
        part=[r for r in records if r["arm"]==arm]
        per_doc[arm]=[sum(r["correct"] for r in part if r["doc"]==d) for d in files]
        table[arm]=dict(n=len(part),ok=sum(per_doc[arm]),errors=sum(bool(r["error"]) for r in part),
                        by_text=per_doc[arm])
    for left,right in [('adaptive','delayed'),('adaptive','direct'),('adaptive','plain'),('adaptive','index')]:
        a,b=([r for r in records if r["arm"]==arm] for arm in [left,right])
        delta=[x["correct"]-y["correct"] for x,y in zip(a,b,strict=True)]
        d=(np.array(per_doc[left])-np.array(per_doc[right]))*(100*len(files)/len(a))
        pairs[left+"-"+right]=dict(**estimate(d),gains=delta.count(1),losses=delta.count(-1))
    return records,{"docs":list(files),"scores":table,"pairs":pairs}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("source",type=Path)
    cli.add_argument("run",type=Path)
    cli.add_argument("stage",choices=["main","pilot"])
    a=cli.parse_args()
    rows,summary=analyse(a.source,a.run,a.stage)
    (a.run/(a.stage+".json")).write_bytes(canonical(summary))
    with (a.run/(a.stage+".csv")).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary,indent=2))
