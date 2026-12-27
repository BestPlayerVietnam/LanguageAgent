"""Replay each generation, audit routing, then join train labels for paired evaluation."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np

from experiments import boundaries as b
from experiments.ascend_boundaries import ROOT, MODELS, ENGINE, VIEW_SHA, CACHE_SHA, get_inputs
from languageagent.corpus import split

PAIRS=(('chosen','random'),('chosen','direct'),('chosen','all'),('chosen','review'),
       ('rewrite','chosen'),('all','review'),('review','direct'))


def audit(folder, views, cache, *, extension=False):
    spec=json.loads((folder/'protocol.json').read_bytes())
    finish=json.loads((folder/'complete.json').read_bytes())
    if finish['n']!=len(views) or spec['name']!=folder.name:
        raise ValueError('Unfinished or mismatched run')
    assert spec['inputs']==[VIEW_SHA,CACHE_SHA]
    assert spec['seed']==42 and spec['temperature']==0 and spec['thinking'] is False
    expected=('experiments/ascend_boundaries.py','experiments/boundaries.py',
              'experiments/term_tools.py','docs/ascend-boundaries.md')
    if spec.get('selection')=='fixed-profile':
        from experiments.ascend_fixed import GEMMA, file_list, validate
        assert extension == (folder.name==GEMMA)
        validate(spec,json.loads((folder/'selection.json').read_bytes()),folder.parent.name)
        expected=file_list(folder.name)
    elif extension:
        from experiments.ascend_extension import EXTRA, EXTRA_FILES, choose, config
        assert folder.name in EXTRA
        expected+=EXTRA_FILES
        records=json.loads((folder/'selection.json').read_bytes())
        mode=choose(records)
        assert spec['profile']==mode
        assert spec['engine']==config(folder.name,mode,len(spec['devices']))
        chosen=records[mode]
        assert chosen['weights']==spec['manifest'] and chosen['model']==spec['name']
        for k in ('devices','engine','code','packages'):
            assert chosen[k]==spec[k]
        for k in ('graph','compilation','draft_tokens'):
            assert chosen['runtime'][k]==spec['runtime'][k]
    else:
        assert spec['engine']==ENGINE
    assert len(spec['code'])==len(expected)
    for name in expected:
        hashes=[v for key,v in spec['code'].items()
                if Path(key).parts[-2:]==Path(name).parts]
        assert hashes==[sha256(Path(name).read_bytes()).hexdigest()]
    assert len(list((folder/'rows').glob('*.json')))==len(views)
    results=[]
    seen=set()
    used=Counter()
    # Totals before deduplication for each stage, not runtime or FLOPs.
    costs={k:Counter() for k in (*b.ARMS,'action')}
    keysum=sha256()
    for j,view in enumerate(views):
        row=json.loads((folder/'rows'/f'{j:03d}.json').read_bytes())
        uid=view['id']
        assert row['id']==uid
        refs=row['refs']
        predictions=row['pred']
        def check(arm,q,key):
            digest=b.digest([uid,q])
            assert refs[arm]==digest
            data=(folder/'raw'/(digest+'.json')).read_bytes()
            raw=json.loads(data)
            costs[arm].update(tokens=raw['tokens'],prompt_tokens=raw['prompt_tokens'],calls=1)
            assert raw['id']==uid and all(raw[k]==v for k,v in q.items())
            if digest not in seen:
                keysum.update(sha256(data).digest())
                used.update({k:raw[k] for k in ('tokens','prompt_tokens')})
            seen.add(digest)
            try:
                value=b.parse(raw,key)
                if key=='query':
                    return b.choices(value)
                if key=='tags':
                    spans=b.decode_tags(value)
                else:
                    spans=b.decode_edits(view,draft,value)
            except ValueError as ex:
                assert arm not in predictions and row['failed'][arm]==str(ex)
                return None
            assert list(map(list,spans))==predictions[arm]
            return spans
        expected_refs={'direct'}
        draft=check('direct',b.tag_query(view),'tags')
        if draft is not None:
            if draft:expected_refs.add('action')
            action=check('action',b.action_query(view,draft),'query') if draft else []
            sets=b.target_sets(uid,len(draft),action or [])
            if action is None:
                for k in ('chosen','random','rewrite'):
                    del sets[k]
            assert sets==row['sets']
            for arm,ids in sets.items():
                observations=[]
                for idx in ids:
                    l,h=draft[idx]
                    vals=sorted(p for p in cache[uid]['spans'] if p[0]<h and p[1]>l)
                    observations.append({'id':idx,'phrases':vals})
                assert row['shown'][arm]==sum(len(t['phrases']) for t in observations)
                if not draft and arm!='rewrite':
                    assert arm not in refs and predictions[arm]==[]
                    continue
                q=b.edit_query(view,draft,observations,rewrite=arm=='rewrite')
                expected_refs.add(arm)
                check(arm,q,'tags' if arm=='rewrite' else 'spans')
        assert set(refs)==expected_refs and set(predictions)<=set(b.ARMS)
        for arm in b.ARMS:
            assert (arm in predictions) != (arm in row['failed'])
        results.append(row)
    assert len(seen)==finish['calls']==len(list((folder/'raw').glob('*.json')))
    return results,dict(used,unique_calls=len(seen),stage_totals=costs,
                         raw_digest=keysum.hexdigest(),weights=spec['manifest'],
                         device=spec['device'],packages=spec['packages'])


def f1(counts):
    tp,fp,fn=counts.T
    return 200.0*tp/(2*tp+fp+fn)


def metrics(rows, docs, weights, *, extension=False):
    scores={}
    pairs={}
    sets={}
    stats={}
    valid={}
    gold=[set(map(tuple,d['terms'])) for d in docs]
    for arm in b.ARMS:
        valid[arm]=np.array([arm in r['pred'] for r in rows])
        sets[arm]=[set(map(tuple,r['pred'].get(arm,[]))) for r in rows]
        c=np.array([[len(g&p),len(p-g),len(g-p)] for p,g in zip(sets[arm],gold)],dtype=np.int64)
        stats[arm]=c
        tp,fp,fn=map(int,c.sum(axis=0))
        scores[arm]=dict(tp=tp,fp=fp,fn=fn,micro=float(f1(c.sum(axis=0))),
                         failed=int((~valid[arm]).sum()), precision=100*tp/(tp+fp) if tp+fp else None,
                         recall=100*tp/(tp+fn), empty=sum(not s and ok.item() for s,ok in zip(sets[arm],valid[arm])))
    for a,z in PAIRS:
        agree=valid[a]&valid[z]
        diff=f1(weights@stats[a])-f1(weights@stats[z])
        lower,upper=np.quantile(diff,[.025,.975])
        changed=gains=losses=0
        for g,pa,pz,ok in zip(gold,sets[a],sets[z],agree):
            if not ok:continue
            gains+=len((g&pa)-pz)
            losses+=len((g&pz)-pa)
            changed+=int(pa!=pz)
        v=dict(delta=scores[a]['micro']-scores[z]['micro'],ci95=[float(lower),float(upper)],
               valid=int(agree.sum()),gains=gains,losses=losses,changed=changed)
        if agree.any():
            v['valid_delta']=float(f1(stats[a][agree].sum(0))-f1(stats[z][agree].sum(0)))
        if (a,z)==PAIRS[0] and not extension:
            v['three_model_ci']=list(map(float,np.quantile(diff,[.025/3,1-.025/3])))
        pairs[a+'-'+z]=v
    route=Counter()
    failures=Counter()
    for row in rows:
        failures.update(arm+':'+why for arm,why in row['failed'].items())
        s=row['sets']
        if 'chosen' not in s:continue
        k=len(s['chosen'])
        n=len(s['all'])
        assert len(s['random'])==k
        route['eligible_mentions']+=n
        route['requested_mentions']+=k
        route['docs_with_draft']+=int(n>0)
        route['any']+=int(k>0)
        route['all']+=int(k==n and n>0)
        route['some']+=int(0<k<n)
        route['none_with_draft']+=int(k==0 and n>0)
        route['nonempty_klan']+=int(row['shown']['chosen']>0)
        for alt in ('chosen','random','all'):
            route[alt+'_hints']+=row['shown'][alt]
        for alt in ('random','all','review'):
            route['same_prompt_'+alt]+=int(n>0 and row['refs'][alt]==row['refs']['chosen'])
    return dict(scores=scores,pairs=pairs,route=dict(route),failures=dict(failures))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('series')
    parser.add_argument('--extension',action='store_true',help='Score the separate two-model replication')
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions required for auditing')
    if not args.series or Path(args.series).name!=args.series or args.series=='..':
        parser.error('Invalid series')
    base=ROOT/args.series
    views,cache=get_inputs()
    models=MODELS
    if args.extension:
        from experiments.ascend_extension import EXTRA
        models=EXTRA
    runs={m:audit(base/m,views,cache,extension=args.extension) for m in models}
    specs=[u for _,u in runs.values()]
    assert len({u['weights'] for u in specs})==len(models)
    assert all(u['packages']==specs[0]['packages'] for u in specs)
    docs=split(Path('data'),'train','ner')
    assert [dict(id=d['id'],tokens=d['tokens']) for d in docs]==views
    assert all(len(set(map(tuple,d['terms'])))==len(d['terms']) for d in docs)
    rng=np.random.default_rng(42)
    n=len(docs)
    weights=np.zeros((10000,n),dtype=np.int64)
    np.add.at(weights,(np.arange(10000)[:,None],rng.integers(n,size=(10000,n))),1)
    summary={'documents':len(docs),'gold':sum(len(d['terms']) for d in docs),'models':{}}
    for model,(rows,usage) in runs.items():
        rec=metrics(rows,docs,weights,extension=args.extension)
        rec['usage']=usage
        summary['models'][model]=rec
    data=json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)
    print(data)
    if (base/'scores.json').exists():
        assert json.loads((base/'scores.json').read_bytes())==summary
    else:
        with (base/'scores.json').open('x',encoding='utf-8') as out:
            out.write(data)


if __name__=='__main__':
    main()
