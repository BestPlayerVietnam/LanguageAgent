"""Post-hoc checks of the locked secondary comparisons.

No model selection. Reweight neither targets nor systems. Familywise intervals
are calculated for all eight secondary mean differences, without relabeling
any of them primary. Error tables describe the fixed numerator changes.
"""
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from .proof_recompute import cases_at, PAIRS, GROUPS


def checks(run):
    cases=cases_at(run,'main')
    arms=PAIRS[1:]
    sample=[]
    errors={}
    for j,ds in enumerate(GROUPS):
        docs=defaultdict(list)
        for key,rows in cases.items():
            if key[0]==ds:
                docs[key[1]].append(rows)
        ordered=[docs[k] for k in sorted(docs)]
        errors[ds]=counts([row for group in ordered for row in group])
        if ds=='lab':continue
        assert all(len(x)==4 for x in ordered)
        # Aggregate exact thirds within text before resampling the documents.
        data=np.array([[sum(round(3*float(r[pair.split('-')[0]]['correct']))-
                             round(3*float(r[pair.split('-')[1]]['correct'])) for r in d)
                        for d in ordered] for pair in arms])
        rng=np.random.default_rng(42+j)
        ix=rng.choice(len(docs),size=(50000,len(docs)))
        sample.append(np.array([np.r_[v.sum(),v[ix].sum(axis=1)] for v in data]))
    errors['external']=counts([r for (ds,_,_),r in cases.items() if ds!='lab'])
    family={}
    for pair,draws in zip(arms,sum(sample)*(100/(960*3))):
        alpha=.025/len(arms)
        ci=np.quantile(draws[1:],[alpha,1-alpha])
        family[pair]=dict(pp=float(draws[0]),bonferroni=ci.tolist())
    return dict(errors=errors,secondary=family)


def counts(rows):
    outcome={}
    for name in ('numbers','arguments','verified','direct'):
        by_type={}
        for label,flag in [('first','1'),('repeat','0')]:
            group=[r[name] for r in rows if r[name]['new']==flag]
            by_type[label]=dict(n=len(group),correct=sum(int(x['correct']) for x in group),
                                 zero=sum(x['answer']=='0' for x in group),
                                 wrong_link=sum(not x['error'] and x['answer']!='0' and x['correct']=='0' for x in group),
                                 failures=sum(bool(x['error']) for x in group))
        outcome[name]=by_type
    for a,b in [('arguments','numbers'),('verified','quote')]:
        x=[r for r in rows if not r[a]['error'] and not r[b]['error']]
        outcome[a+'-'+b]=dict(changed=sum(r[a]['answer']!=r[b]['answer'] for r in x),
                                gains=sum(int(r[a]['correct'])>int(r[b]['correct']) for r in x),
                                losses=sum(int(r[a]['correct'])<int(r[b]['correct']) for r in x))
    ties={}
    for m in range(4):
        by_count=[x for x in rows if x['vote']['answer']!='null'
                  and len(set(json.loads(x['vote']['answer'])))==3
                  and sum(int(x[k]['correct']) for k in ('direct','review','blind'))==m]
        ties[m]=dict(n=len(by_count),new_ok=sum(int(x['verified']['correct'])*int(x['verified']['new']) for x in by_count),
                     verified=sum(int(x['verified']['correct']) for x in by_count),
                     vote=sum(float(x['vote']['correct']) for x in by_count))
        assert abs(ties[m]['vote']-ties[m]['n']*m/3)<1e-8
    outcome['split']=ties
    return outcome


if __name__=='__main__':
    root=Path(sys.argv[1])
    result=checks(root)
    (root/'sensitivity.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result['secondary']['arguments-numbers'])
