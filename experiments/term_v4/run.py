"""Cross-fit only on RuSERRC train. Refuse to overwrite any different run."""
import argparse
import json
from pathlib import Path
from importlib.metadata import version
from languageagent.corpus import split
from experiments.term_tools import DocumentTools
from . import model,source,study,score

v2=source.v2


def files():
    paths=sorted(Path('experiments/term_v4').glob('*.py'))+[Path('docs/term-v4.md'),
        Path('experiments/team_score.py'),Path('experiments/boundaries_score.py'),
        Path('experiments/term_team.py'),Path('experiments/term_tools.py')]
    return v2.sources() | {f.as_posix():v2.raw_hash(f) for f in paths}


def blocks(views):
    # Keep common ID prefixes together and merge any identical normalized texts.
    groups=[v['id'].split('_',1)[0] for v in views]
    seen={}
    for i,v in enumerate(views):
        text=' '.join(v['tokens']).casefold()
        prev=seen.setdefault(text,i)
        if groups[prev]!=groups[i]:
            a,b=groups[i],groups[prev]
            groups=[b if x==a else x for x in groups]
    if len(set(groups))<2 or len(set(v['id'] for v in views))!=len(views):
        raise ValueError("Invalid folds")
    return groups


def specification(phase):
    return dict(code=files(),packages={p:version(p) for p in ('numpy','scipy')},
                phase=phase,arms=list(study.ARMS),seed=42,models=list(source.MODELS),
                calibration='leave-one-prefix-out',protocol='train-only')


def calculate(name,data,views,docs,folds,base):
    rows=[dict(id=v['id'],fold=f,pred={},trace={},catalog=[list(x.span) for x in model.flatten(d)],
               sizes=list(map(len,d.groups)),draft_cost=r['draft_cost']) for (d,_),v,f,r in
          zip(data,views,folds,base,strict=True)]
    routed=[(study.routed(d,x['route']),a) for (d,a),x in zip(data,base,strict=True)]
    for block in sorted(set(folds)):
        test=[i for i,f in enumerate(folds) if f==block]
        for variant in study.VARIANTS:
            inputs=routed if variant=='judge' else data
            train=[(d,r,frozenset(map(tuple,y['terms']))) for (d,r),y,f in
                   zip(inputs,docs,folds,strict=True) if f!=block]
            fitted=model.fit(train,variant)
            for i in test:
                doc,answers=inputs[i]
                pred,trace=study.predict(doc,fitted,answers,variant)
                rows[i]['pred'].update(pred)
                rows[i]['trace'][variant]=trace
                rows[i]['train_ids']=list(fitted.train_ids)
        print('FOLD',name,block,len(train),len(test),flush=True)
    for i,r in enumerate(rows):
        if set(r['pred'])!=set(study.ARMS):
            raise ValueError("Incomplete interventions")
        previous=v2.read(v2.PARENT/name/'rows'/f'{i:03d}.json')
        if previous['id']!=r['id'] or base[i]['id']!=r['id']:
            raise ValueError("Unpaired references")
        r['pred'].update(base[i]['pred'])
        r['pred'].update({'v1_'+k:previous['pred'][k] for k in score.V1})
        for pred in r['pred'].values():
            DocumentTools.from_public(views[i],pred)
    return rows


def run(phase,replay=False):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    folder=source.ROOT/phase
    path=folder/'evidence.json'
    archive=v2.read(path)
    views,cache=v2.get_inputs()
    forms=v2.morphology()
    if phase=='pilot':
        views=views[:source.PREFIX]
    if (archive['phase']!=phase or (phase=='train' and len(views)!=79)
            or (phase=='train' and archive['parent']!=v2.raw_hash(v2.SERIES/'scores.json'))):
        raise ValueError("Cache belongs to another study")
    folds=blocks(views)
    manifest=specification(phase)|dict(cache=v2.raw_hash(path),folds=folds,inputs=study.digest(views))
    def seal(path,value):
        if replay:
            if v2.read(path)!=json.loads(json.dumps(value,allow_nan=False)):
                raise ValueError(f"Replay differs at {path}")
        else:
            v2.save(path,value)
    seal(folder/'protocol.json',manifest)
    inputs={m:source.inputs(m,archive,views,cache,forms) for m in source.MODELS}
    docs=split(Path('data'),'train','ner')[:len(views)]
    if views!=[dict(id=d['id'],tokens=d['tokens']) for d in docs]:
        raise ValueError("Unexpected train order")
    records={}
    for m in source.MODELS:
        base=archive['models'][m]['rows']
        rows=calculate(m,inputs[m],views,docs,folds,base)
        seal(folder/m/'rows.json',rows)
        records[m]=rows
    results=score.evaluate(records,docs,folds)
    results['protocol']=v2.raw_hash(folder/'protocol.json')
    results['rows']={m:v2.raw_hash(folder/m/'rows.json') for m in source.MODELS}
    if files()!=manifest['code'] or v2.raw_hash(path)!=manifest['cache']:
        raise RuntimeError("Source drift")
    seal(folder/'scores.json',results)
    print('REPLAYED' if replay else 'SCORED',phase,results['documents'],results['small']['feedback'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',required=True,choices=('pilot','train'))
    parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    run(args.phase,args.replay)
