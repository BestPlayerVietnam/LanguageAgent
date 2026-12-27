"""Gold labels are read only here. Documents are the resampling units."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .coref_multi import DESIGN, inputs
from .coref_feedback import ARMS

COMPARISONS=(("interactive","parallel"),("interactive","direct"),("parallel","direct"),
             ("independent","direct"),("interactive","independent"))


def evaluate(rows):
    report={}
    pooled={}
    for ds in DESIGN:
        records=[r for r in rows if r['dataset']==ds]
        names=sorted({r["doc"] for r in records})
        scores={}
        strata={}
        for k in ARMS:
            z=[r for r in records if r['arm']==k]
            scores[k]=dict(n=len(z),correct=sum(r["correct"] for r in z),
                           invalid=sum(bool(r['error']) for r in z),
                           tokens=sum(r["tokens"] for r in z),
                           first=sum(r["new"] for r in z),
                           first_correct=sum(r['new']*r['correct'] for r in z))
            strata[k]=np.array([[r['correct'] for r in z if r["doc"]==d] for d in names],dtype=np.int64)
        contrasts={}
        for a,b in COMPARISONS:
            key=a+'-'+b
            changes=strata[a]-strata[b]
            diff=changes.mean(axis=1)*100
            rng=np.random.default_rng(42+list(DESIGN).index(ds))
            samples=rng.choice(diff,size=(50000,len(diff))).mean(axis=1)
            pooled.setdefault(key,[]).append((float(diff.mean()),samples))
            contrasts[key]=dict(pp=float(diff.mean()),ci=np.percentile(samples,[2.5,97.5]).tolist(),
                gains=int((changes==1).sum()),losses=int((changes==-1).sum()),
                positive=int((diff>0).sum()),negative=int((diff<0).sum()),
                simultaneous=np.percentile(samples,[.025/3*100,(1-.025/3)*100]).tolist())
        report[ds]=dict(n_docs=len(names),scores=scores,contrasts=contrasts)
    report['macro']={}
    for key,points in pooled.items():
        for subset,values in (('all',points),('external',points[1:])):
            report['macro'].setdefault(subset,{})[key]=dict(
                pp=float(np.mean([x for x,_ in values])),
                ci=np.percentile(np.mean([s for _,s in values],axis=0),[2.5,97.5]).tolist())
    return report


def collect(lab,external,run,stage):
    plan=json.loads((run/"lock.json").read_bytes())["docs"]
    all_rows=[]
    for ds,name,sig,(doc,labels) in inputs(lab,external):
        key=ds+'/'+name
        if key not in plan:
            continue
        if plan[key]["sha256"]!=sig:
            raise ValueError("Corpus drift")
        for t in plan[key][stage]:
            folder=run/stage/key/str(t)
            group=labels[t-1]
            earlier={i+1 for i,c in enumerate(labels[:t-1]) if c==group}
            outputs=json.loads((folder/'result.json').read_bytes())["rows"]
            stats={f.stem:json.loads(f.read_bytes()) for f in folder.glob('*.json') if f.stem!='result'}
            for k in ARMS:
                out=outputs[k]
                tokens=sum(stats[q]['prompt']+stats[q]['completion'] for q in out['steps'])
                all_rows.append(dict(dataset=ds,doc=name,target=t,arm=k,
                    new=int(not earlier),answer=out["answer"],error=out["error"],
                    correct=int(out["answer"] in (earlier or {0})),tokens=tokens))
    assert len(all_rows)==len(ARMS)*sum(len(v[stage]) for v in plan.values())
    return all_rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('lab',type=Path)
    p.add_argument('run',type=Path)
    p.add_argument('stage',choices=['pilot','main'])
    p.add_argument('--external',type=Path,default=Path("data/external"))
    args=p.parse_args()
    rows=collect(args.lab,args.external,args.run,args.stage)
    with (args.run/(args.stage+".csv")).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result=evaluate(rows)
    (args.run/(args.stage+'.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
    print('rows',len(rows))
