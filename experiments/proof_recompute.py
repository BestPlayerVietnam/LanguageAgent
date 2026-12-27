"""Portable independent resampling from a score table, without provider access."""
from collections import defaultdict
import csv
import json
import sys
from pathlib import Path
import numpy as np

GROUPS=('rucoco','gum','lab')
ROLES=('direct','review','blind','numbers','arguments','quote','verified','vote')
PAIRS=('verified-vote','verified-arguments','verified-quote','quote-arguments',
       'arguments-numbers','numbers-blind','verified-blind','verified-direct','verified-review')


def cases_at(run,stage):
    cases=defaultdict(dict)
    with (run/(stage+'.csv')).open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            k=(r['dataset'],r['doc'],int(r['target']))
            assert r['role'] not in cases[k]
            cases[k][r['role']]=r
    assert len(cases)==(1032 if stage=='main' else 9)
    for case in cases.values():
        assert set(case)==set(ROLES)
        assert len({r['new'] for r in case.values()})==len({r['found'] for r in case.values()})==1
        for r in case.values():
            assert 0<=float(r['correct'])<=1
            assert not r['error'] or float(r['correct'])==0
        xs=[case[name] for name in ('direct','review','blind')]
        ids=[json.loads(x['answer']) for x in xs]
        vote=case['vote']
        if None in ids:
            assert vote['error'] and json.loads(vote['answer']) is None
        else:
            assert json.loads(vote['answer'])==ids
            hits=[int(r['correct']) for r in xs]
            counts=[ids.count(v) for v in ids]
            credit=np.mean([c for c,n in zip(hits,counts) if n==max(counts)])
            assert abs(float(vote['correct'])-credit)<1e-12
        assert int(vote['tokens'])==sum(int(x['tokens']) for x in xs)
    return cases


def describe(items):
    out={}
    for role in ROLES:
        rows=[r[role] for r in items]
        hits=[float(r['correct']) for r in rows]
        out[role]=dict(n=len(rows),correct=sum(hits),first=sum(int(r['new']) for r in rows),
                       first_ok=sum(h*int(r['new']) for h,r in zip(hits,rows)),
                       failures=sum(bool(r['error']) for r in rows),
                       tokens=sum(int(r['tokens']) for r in rows))
    return out


def breakdown(items):
    def summarize(group):
        valid=[x for x in group if not (x['verified']['error'] or x['quote']['error'])]
        return dict(n=len(group),verified=sum(int(x['verified']['correct']) for x in group),
                    vote=sum(float(x['vote']['correct']) for x in group),
                    two_or_more=sum(sum(int(x[k]['correct']) for k in ('direct','review','blind'))>=2 for x in group),
                    quote_found=sum(x['review']['found']=='True' for x in group),
                    unavailable=len(group)-len(valid),
                    changes=sum(x['verified']['answer']!=x['quote']['answer'] for x in valid),
                    gains=sum(x['verified']['correct']>x['quote']['correct'] for x in valid),
                    losses=sum(x['verified']['correct']<x['quote']['correct'] for x in valid))
    strata={k:[] for k in ('unavailable','unanimous','two','split','first','repeated','found','missing','invalid_review')}
    for x in items:
        ids=json.loads(x['vote']['answer'])
        label=('unavailable' if ids is None else ('unanimous','two','split')[len(set(ids))-1])
        strata[label].append(x)
        strata['first' if x['direct']['new']=='1' else 'repeated'].append(x)
        strata[{'True':'found','False':'missing','':'invalid_review'}[x['review']['found']]].append(x)
    return {k:summarize(v) for k,v in [('all',items),*strata.items()]}


def bounds(samples,truth):
    q=np.quantile(samples[1:],(.025,.975,.0125,.9875))
    out=dict(pp=float(samples[0]),ci=q[:2].tolist(),adjusted=q[2:].tolist())
    for key in out:
        assert np.allclose(truth[key],out[key],atol=1e-8,rtol=0)
    return out


def recalc(run,stage):
    table=cases_at(run,stage)
    ref=json.loads((run/(stage+'.json')).read_bytes())
    pooled=[]
    output={}
    for j,name in enumerate(GROUPS):
        order=sorted(key for key in table if key[0]==name)
        rows=[table[k] for k in order]
        count=len({k[1] for k in order})
        assert len(rows)==(3 if stage=='pilot' else 72 if j==2 else 480)
        assert count==(3 if stage=='pilot' else 12 if j==2 else 120)
        report=describe(rows)
        for role in ROLES:
            for field in report[role]:
                assert np.isclose(report[role][field],ref[name]['scores'][role][field])
        diag=breakdown(rows)
        assert diag['all']['quote_found']==ref[name]['quote_matches']
        # Convert each gain to thirds of a correct case. Pool by document first.
        cube=np.array([[round(3*float(r[k]['correct'])) for k in ROLES] for r in rows])
        sums=cube.reshape(count,-1,len(ROLES)).sum(axis=1)
        weights=np.zeros((50001,count),dtype=np.int32)
        weights[0]=1
        ix=np.random.default_rng(42+j).choice(count,size=(50000,count))
        np.add.at(weights[1:],(np.arange(50000)[:,None],ix),1)
        totals=weights@sums
        deltas=[]
        for key in PAIRS:
            a,b=map(ROLES.index,key.split('-'))
            deltas.append((totals[:,a]-totals[:,b])*100/(3*len(rows)))
        contrasts={k:bounds(v,ref[name]['contrasts'][k]) for k,v in zip(PAIRS,deltas)}
        output[name]=dict(scores=report,contrasts=contrasts,diagnostic=diag,docs=count)
        if j<2:pooled.append(np.array(deltas))
    main=[row for key,row in table.items() if key[0]!='lab']
    output['external']=dict(scores=describe(main),diagnostic=breakdown(main),
        contrasts={k:bounds(v,ref['external'][k]) for k,v in zip(PAIRS,(pooled[0]+pooled[1])/2)})
    (run/(stage+'-check.json')).write_text(json.dumps(output,indent=2),encoding='utf-8')
    return output


if __name__=='__main__':
    for stage in (sys.argv[2:] or ['pilot','main']):
        recalc(Path(sys.argv[1]),stage)
        print(stage,'verified')
