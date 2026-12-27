"""Descriptive uncertainty for the previously specified routing replay.

Sampling unit is a document. Recompute eligibility and matched routing fraction
in each draw. Failed inputs count as failures regardless of the chosen policy.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np


def compare(folder):
    groups=defaultdict(dict)
    with (folder/'main.csv').open(encoding='utf8') as src:
        for r in csv.DictReader(src):
            groups[r['dataset'],r['doc'],r['target']][r['arm']]=r
    point=json.loads((folder/'routing.json').read_bytes())
    out={}
    pooled=defaultdict(list)
    for j,ds in enumerate(('lab','rucoco','litbank')):
        by_doc=defaultdict(list)
        for (source,name,target),g in groups.items():
            if source!=ds:
                continue
            a,b,c=g['direct'],g['independent'],g['parallel']
            valid=not (a['error'] or b['error'])
            request=valid and (a['answer']!=b['answer'])
            draft=int(a['correct'])
            full=int(c['correct'])
            selected=full if request else int(valid)*draft
            by_doc[name].append([1,valid,request,valid*draft,full,selected,draft])
        v=np.array([np.sum(by_doc[d],axis=0) for d in sorted(by_doc)])
        rng=np.random.default_rng(42+j)
        draws=rng.integers(0,len(v),size=(50000,len(v)))
        # Exact original in row 0, resampling draws below.
        n,ok,k,a,b,z,raw=np.vstack([v.sum(axis=0),v[draws].sum(axis=1)]).T
        assert z[0]==point[ds]['conditional'] and k[0]==point[ds]['arbitrate']
        rand=a+(b-a)*k/ok
        assert abs(rand[0]-point[ds]['random_expected'])<1e-8
        arms={'random_expected':rand,'always':b,'direct':raw}
        out[ds]={}
        for name,q in arms.items():
            effects=100*(z-q)/n
            pooled[name].append(effects)
            out[ds][name]=stats(effects)
    for name,v in pooled.items():
        for key,values in [('macro',v),('external',v[1:])]:
            out.setdefault(key,{})[name]=stats(np.mean(values,axis=0))
    return out


def stats(effects):
    return {'pp':float(effects[0]),'simultaneous':np.percentile(effects[1:],[2.5/3,100-2.5/3]).tolist(),'ci':np.percentile(effects[1:],[2.5,97.5]).tolist()}


if __name__=='__main__':
    root=Path(sys.argv[1])
    result=compare(root)
    (root/'routing-ci.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result['macro'])
