"""Analysis specified in proof_plan.md. No provider client required."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np

from .coref_proof import ARMS
from .proof_data import DESIGN, corpus

PAIRS=(('verified','vote'),('verified','arguments'),('verified','quote'),('quote','arguments'),
       ('arguments','numbers'),('numbers','blind'),('verified','blind'),('verified','direct'),
       ('verified','review'))


def credit(value,allowed):
    if value is None:
        return 0
    if isinstance(value,list):
        counts=Counter(value)
        winners=[k for k,n in counts.items() if n==max(counts.values())]
        return sum(k in allowed for k in winners)/len(winners)
    return int(value in allowed)


def collect(lab,ext,run,stage):
    plan=json.loads((run/'lock.json').read_bytes())['docs']
    rows=[]
    for ds,doc,sig,(_,gold) in corpus(lab,ext):
        key=ds+'/'+doc
        if key not in plan:continue
        assert sig==plan[key]['sha256']
        for t in plan[key][stage]:
            prev={j for j,c in enumerate(gold[:t-1],1) if c==gold[t-1]}
            folder=run/stage/key/str(t)
            item=json.loads((folder/'result.json').read_bytes())
            logs={f.stem:json.loads(f.read_bytes()) for f in folder.glob('*.json') if f.stem!='result'}
            for role in ARMS:
                row=item['rows'][role]
                total=sum(logs[k]['prompt']+logs[k]['completion'] for k in row['steps'])
                x=row['answer']
                rows.append(dict(dataset=ds,doc=doc,target=t,role=role,new=int(not prev),
                                 found=item['found'],answer=json.dumps(x),error=row['error'],
                                 correct=credit(x,prev or {0}),tokens=total))
    assert len(rows)==len(ARMS)*sum(len(a[stage]) for a in plan.values())
    return rows


def interval(values):
    return dict(pp=float(values[0]),ci=np.percentile(values[1:],[2.5,97.5]).tolist(),
                adjusted=np.percentile(values[1:],[1.25,98.75]).tolist())


def report(rows):
    out={}
    all_draws=[]
    for i,ds in enumerate(DESIGN):
        a=[r for r in rows if r['dataset']==ds]
        names=sorted({r['doc'] for r in a})
        scores={}
        vectors={}
        for k in ARMS:
            selected=[r for r in a if r['role']==k]
            scores[k]=dict(n=len(selected),correct=sum(r["correct"] for r in selected),
                           first=sum(r["new"] for r in selected),
                           first_ok=sum(r["correct"]*r["new"] for r in selected),
                           failures=sum(bool(r["error"]) for r in selected),
                           tokens=sum(r["tokens"] for r in selected))
            vectors[k]=np.array([np.mean([r['correct'] for r in selected if r['doc']==d]) for d in names])
        delta=np.stack([100*(vectors[a]-vectors[b]) for a,b in PAIRS])
        rng=np.random.default_rng(42+i)
        ix=rng.integers(len(names),size=(50000,len(names)))
        draws=np.array([np.r_[v.mean(),v[ix].mean(axis=1)] for v in delta])
        all_draws.append(draws)
        out[ds]=dict(scores=scores,quote_matches=sum(r['found'] is True for r in a if r['role']=='review'),
                     contrasts={x+'-'+y:interval(v) for (x,y),v in zip(PAIRS,draws)})
    out['external']={x+'-'+y:interval(v) for (x,y),v in zip(PAIRS,np.mean(all_draws[:2],axis=0))}
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('lab',type=Path)
    parser.add_argument('run',type=Path)
    parser.add_argument('stage',choices=['main','pilot'])
    parser.add_argument('--external',type=Path,default=Path('data/external'))
    args=parser.parse_args()
    rows=collect(args.lab,args.external,args.run,args.stage)
    with (args.run/(args.stage+'.csv')).open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result=report(rows)
    (args.run/(args.stage+'.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
    print(args.stage,len(rows))
