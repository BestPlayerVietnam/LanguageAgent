"""Audit already generated S and B replies. No scoring or label access during export."""
import argparse
from .model import Answers,public
from .study import digest
from experiments.term_v2 import run as v2, protocol as source

MODELS=v2.MODELS5
ROOT=v2.SERIES.parent/'p08'
BASES=('id_agent','id_hidden','id_plain','bio_agent','id_permuted')
PREFIX=43


def packet(m,views,cache,forms):
    base=v2.SERIES/m
    spec=v2.read(base/'protocol.json')
    v2.checked(m,spec)
    if {k:v for k,v in spec.items() if k!='runtime'}!=v2.read(base/'launch.json'):
        raise ValueError("Unregistered V2 run")
    output=[]
    for i,view in enumerate(views):
        r,raw=v2.run_one(m,i,view,cache,forms)
        if r['failed'] or set(r['pred'])!=set(source.ARMS):
            raise ValueError("Incomplete V2 record")
        signals=[]
        routes=[]
        for panel in r['panels']:
            if panel['pool']!='pool':
                continue
            route=panel['routes']['id_agent']
            if route!=panel['routes']['id_hidden'] or len(route)!=len(panel['items']) or set(route)-set('SB'):
                raise ValueError("Mismatched V2 question plan")
            routes.extend(route)
            yes,no=[raw[panel['judge'][k]] for k in ('id_agent','id_hidden')]
            if (yes['prompt_tokens']!=no['prompt_tokens'] or yes['grammar']!=no['grammar']
                    or yes['messages'][0]!=no['messages'][0]):
                raise ValueError("Unpaired V2 editors")
            group=[]
            for j,item in enumerate(panel['items'],1):
                keys=panel['checks'][str(j)]
                pair=[]
                for name in 'SB':
                    rec=raw[keys[name]]
                    bit=source.parse(rec)
                    if bit not in ('N','Y'):
                        raise ValueError("Invalid address reply")
                    pair.append([int(bit=='Y'),rec['prompt_tokens'],rec['tokens']])
                group.append([item['lo'],item['hi'],item['sources'],*pair])
            actual=yes['messages'][1]['content'].splitlines()
            masked=no['messages'][1]['content'].splitlines()
            if actual[:2]!=masked[:2] or len(masked)!=2+len(group):
                raise ValueError("Editor input mismatch")
            for a,h,x,k in zip(actual[2:],masked[2:],group,route,strict=True):
                if h!=a[:-1]+'?' or a[-1]!='NY'[x[3 if k=='S' else 4][0]]:
                    raise ValueError("Unexpected editor signal")
            signals.append(group)
        origin=[raw[k] for k in r['seeds']]
        output.append(dict(id=r['id'],sha=v2.raw_hash(base/'rows'/f'{i:03d}.json'),
                        calls=r['calls'],draft_cost=[sum(x[k] for x in origin) for k in ('prompt_tokens','tokens')],
                        signals=signals,route=''.join(routes),pred={k:r['pred'][k] for k in BASES}))
    return dict(name=m,protocol=v2.raw_hash(base/'protocol.json'),weights=spec['manifest'],rows=output)


def export(pilot):
    views,cache=v2.get_inputs()
    forms=v2.morphology()
    if not pilot:
        overview=v2.read(v2.SERIES/'scores.json')
        if (overview['documents']!=len(views) or len(views)!=79
                or set(overview['models'])!=set(MODELS)):
            raise ValueError("Wait for all V2 results")
    if pilot:
        views=views[:PREFIX]
    models={}
    for m in MODELS:
        models[m]=packet(m,views,cache,forms)
        print('REPLAYED',m,len(views),flush=True)
    data=dict(phase='pilot' if pilot else 'train',views=digest(views),models=models,
              parent=None if pilot else v2.raw_hash(v2.SERIES/'scores.json'))
    path=ROOT/data['phase']/'evidence.json'
    v2.save(path,data)
    print('EXPORTED',path,v2.raw_hash(path),flush=True)


def inputs(m,archive,views,cache,forms):
    if digest(views)!=archive['views'] or set(archive['models'])!=set(MODELS):
        raise ValueError("Changed inputs")
    model=archive['models'][m]
    if model['name']!=m or model['weights']!=v2.read(v2.PARENT/m/'protocol.json')['manifest']:
        raise ValueError("Changed model")
    inputs=[]
    for i,(v,row) in enumerate(zip(views,model['rows'],strict=True)):
        if v['id']!=row['id']:
            raise ValueError("Document mismatch")
        seeds,sets=source.prepare(v,cache,lambda ref:v2.read(v2.PARENT/m/'raw'/(ref+'.json')))
        if seeds!=v2.read(v2.PARENT/m/'rows'/f'{i:03d}.json')['refs']['full'][:2]:
            raise ValueError("Draft mismatch")
        panels=sets['pool']
        doc=public(v,panels,forms)
        s,b,costs=[],[],[]
        for panel,r in zip(panels,row['signals'],strict=True):
            for x,(lo,hi,src,one,two) in zip(panel,r,strict=True):
                if (x.lo,x.hi,x.sources)!=(lo,hi,src):
                    raise ValueError("Signals refer to another catalog")
                if one[0] not in (0,1) or two[0] not in (0,1) or min(*one[1:],*two[1:])<=0:
                    raise ValueError("Incomplete reply")
                s.append(one[0])
                b.append(two[0])
                costs.append((tuple(one[1:]),tuple(two[1:])))
        inputs.append((doc,Answers(tuple(s),tuple(b),tuple(costs))))
    return inputs


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Enable checks")
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    export(parser.parse_args().pilot)
