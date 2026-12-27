"""Gold labels are read only here. Documents are the resampling units."""
import argparse
import csv
import json
from pathlib import Path

from .coref_multi import inputs
ARMS=("direct","independent","parallel")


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
    print("records",len(rows))
