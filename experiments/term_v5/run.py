"""Paired replay, nested fitting and scoring. V5 has no model or network client."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from experiments.term_v3 import memory
from experiments.term_v4 import run as v4, model, source, study, score
from experiments.term_v4_controls import measure
from . import controller, history, learn

v2 = source.v2
ROOT = source.ROOT.parent/'p09'
MODELS = source.MODELS
FAMILIES = {
    'primary': {'agency':('closed/f1','read/f1')},
    'memory': {'read':('read/f1','off/f1'), 'alignment':('read/f1','shuffled/f1'),
               'writer_added':('read/f1','drafts/f1'), 'drafts_added':('read/f1','writer/f1'),
               'boundary_write':('read/f1','blind_write/f1'),
               'drafts_only':('drafts/f1','off/f1'), 'writer_only':('writer/f1','off/f1')},
    'factorial': {'agency_map':('closed/map','read/map'),
                  'math_closed':('closed/f1','closed/map'), 'math_read':('read/f1','read/map'),
                  'interaction':('closed/f1','read/f1','closed/map','read/map')},
    'system': {'total':('closed/f1','off/f1'), 'total_map':('closed/map','off/map')}
}


def spec(phase):
    paths = [Path('experiments/term_v5')/(k+'.py') for k in ('__init__','history','controller','learn','run')]
    paths += [Path('docs/term-v5.md'),Path('experiments/term_v4_controls.py'),Path('experiments/term_v3/memory.py')]
    return dict(parent=v4.specification(phase), code={p.as_posix():v2.raw_hash(p) for p in paths},
                contrasts={k:{s:list(t) for s,t in v.items()} for k,v in FAMILIES.items()},
                arms=list(controller.KEYS),outer='leave-one-prefix-out',inner=2)


def inputs(phase):
    if phase not in ('pilot','train'):
        raise ValueError('Restricted to train')
    parent = source.ROOT/phase
    scores, archive, proto = [v2.read(parent/k) for k in ('scores.json','evidence.json','protocol.json')]
    if (scores['protocol']!=v2.raw_hash(parent/'protocol.json') or archive['phase']!=phase
            or proto['cache']!=v2.raw_hash(parent/'evidence.json')
            or any(proto[k]!=v for k,v in v4.specification(phase).items())
            or (phase=='train' and archive['parent']!=v2.raw_hash(v2.SERIES/'scores.json'))):
        raise ValueError('Unverified V4 input')
    n = source.PREFIX if phase=='pilot' else 79
    views,cache = v2.get_inputs()
    views = views[:n]
    docs = v4.split(Path('data'),'train','ner')[:n]
    folds = v4.blocks(views)
    if (len(views)!=n or scores['documents']!=n or proto['inputs']!=study.digest(views)
            or folds!=proto['folds'] or views!=[dict(id=d['id'],tokens=d['tokens']) for d in docs]):
        raise ValueError('Fold or text mismatch')
    return views,cache,archive,scores,folds,[set(map(tuple,d['terms'])) for d in docs]


def paired(name,phase):
    views,cache,archive,scores,folds,gold = inputs(phase)
    path = source.ROOT/phase/name/'rows.json'
    if v2.raw_hash(path)!=scores['rows'][name]:
        raise ValueError('Changed parent rows')
    data = source.inputs(name,archive,views,cache,v2.morphology())
    tables = [history.book(v,d) for v,(d,_) in zip(views,data,strict=True)]
    refs = v2.read(path)
    for (d,a),r in zip(data,refs,strict=True):
        if (d.uid!=r['id'] or [list(x.span) for x in model.flatten(d)]!=r['catalog']
                or list(map(len,d.groups))!=r['sizes']):
            raise ValueError('Changed catalog')
    return views,data,tables,refs,folds,gold


def verify(pred,trace,ref):
    if set(pred)!=set(controller.KEYS):
        raise ValueError('Missing ablation')
    for d in study.DECODERS:
        if pred['off/'+d]!=ref['pred']['adaptive/'+d]:
            raise ValueError('V4 replication failed')
    v = ref['trace']['full']['adaptive']
    if ([e[:2] for e in trace['off']['transcript']]!=[list(e) for e in zip(v['targets'],v['answers'],strict=True)]
            or any(t['queries']!=v['queries'] for t in trace.values())
            or any(trace['off'][k]!=v[k] for k in ('prompt','generated'))):
        raise ValueError('Changed V4 queries')


def work(task):
    name,phase,out = task
    views,data,tables,refs,folds,gold = paired(name,phase)
    records,registry = [None]*len(views), {}
    for block in sorted(set(folds)):
        fit,beta,journal = learn.train(data,tables,gold,folds,block)
        registry[block] = dict(inner=journal,coef=beta.tolist(),train=list(fit.train_ids))
        for i,f in enumerate(folds):
            if f!=block:
                continue
            doc,ans = data[i]
            b = controller.base(doc,fit,ans.semantic)
            if refs[i]['train_ids']!=list(fit.train_ids):
                raise ValueError('Changed training block')
            pred,trace = controller.predict(tables[i],b,beta,ans)
            verify(pred,trace,refs[i])
            for seq in pred.values():
                v4.DocumentTools.from_public(views[i],seq)
            records[i] = dict(id=doc.uid,fold=f,ratio=b.ratio,signature=tables[i].signature,
                              pred=pred,trace=trace)
    path = out/name/'rows.json'
    v2.save(path,dict(fits=registry,rows=records))
    print('REPLAYED',name,len(records),flush=True)
    return name,v2.raw_hash(path)


def jobs(tasks,func,workers):
    if workers==1:
        return dict(map(func,tasks))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(func,tasks))


def compare(points,draws,families):
    small = MODELS[:-1]
    means = {k:float(np.mean([points[m][k] for m in small])) for k in points[small[0]]}
    effects = {}
    for group,family in families.items():
        for k,arms in family.items():
            terms = list(zip((1,-1,-1,1),arms))
            sample = np.mean([sum(s*draws[m][arm] for s,arm in terms) for m in small],axis=0)
            point = sum(s*means[arm] for s,arm in terms)
            effects[k] = score.summary(sample,point,len(family))|dict(family_name=group)
    return means,effects


def diagnostics(records,gold):
    totals, usage = Counter(), {k:Counter() for k in controller.MODES}
    for r,y in zip(records,gold,strict=True):
        for k,t in r['trace'].items():
            usage[k].update({s:t[s] for s in ('queries','prompt','generated')})
        a,b = (r['trace'][k]['transcript'] for k in ('read','closed'))
        old,new,off = (set(map(tuple,r['pred'][k+'/f1'])) for k in ('read','closed','off'))
        changes = sum(x[0]!=z[0] for x,z in zip(a,b,strict=True))
        if not changes and old!=new:
            raise ValueError('Same transcript changed outcome')
        totals.update(groups=len(a),moved=changes,changed_docs=int(old!=new),
                      memory_changed_docs=int(old!=off),added_tp=len((new-old)&y),
                      lost_tp=len((old-new)&y),added_fp=len((new-old)-y),removed_fp=len((old-new)-y))
    return dict(diagnostics=totals,usage=usage)


def weights(folds):
    groups = sorted(set(folds))
    return score.bootstrap(len(groups))[:,[groups.index(k) for k in folds]]


def calculate(phase,workers):
    out = ROOT/phase
    manifest = spec(phase) | dict(parent_scores=v2.raw_hash(source.ROOT/phase/'scores.json'))
    v2.save(out/'registration.json',manifest)
    views,_,_,parent,folds,gold = inputs(phase)
    hashes = jobs([(m,phase,out) for m in MODELS],work,workers)
    w = weights(folds)
    draws,points,results = {},{},{}
    for m in MODELS:
        path = out/m/'rows.json'
        if hashes[m]!=v2.raw_hash(path):
            raise ValueError('Changed predictions')
        records = v2.read(path)['rows']
        if [r['id'] for r in records]!=[v['id'] for v in views]:
            raise ValueError('Unpaired documents')
        stats,dist = {},{}
        for arm in controller.KEYS:
            stats[arm],dist[arm] = measure([r['pred'][arm] for r in records],gold,w)
        if stats['off/f1']!=parent['models'][m]['scores']['adaptive/f1']:
            raise ValueError('Quality differs from V4')
        draws[m] = dist
        points[m] = {k:v['micro'] for k,v in stats.items()}
        results[m] = diagnostics(records,gold)|dict(scores=stats,sha256=hashes[m])
    means,effects = compare(points,draws,FAMILIES)
    result = dict(phase=phase,documents=len(views),blocks=len(set(folds)),gold=sum(map(len,gold)),
                  registration=v2.raw_hash(out/'registration.json'),bootstrap=score.N_BOOT,
                  means=means,effects=effects,models=results)
    if manifest!=spec(phase)|dict(parent_scores=v2.raw_hash(source.ROOT/phase/'scores.json')):
        raise RuntimeError('Registration drift')
    v2.save(out/'scores.json',result)
    print('SCORED',phase,effects['agency'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',required=True,choices=('pilot','train'))
    parser.add_argument('--workers',type=int,default=1)
    args = parser.parse_args()
    calculate(args.phase,args.workers)
