"""Additional open-loop and conditional plans. Separate from registered V4."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from experiments.term_v4 import run as parent, model, source, study, score
from experiments.term_v4_controls import measure
from . import solver

v2 = source.v2
PAIRS = {k+'_'+d:(k+'/'+d, 'open/'+d) for k in ('sb','bs','free') for d in ('map','f1')}
PAIRS.update(interaction=('sb/f1','open/f1','sb/map','open/map'),
             objective=('open/f1','open/map'), checks=('open/f1','prior/f1'))


def registration(phase):
    paths = sorted(Path('experiments/term_pairs').glob('*.py')) + [
        Path('experiments/term_v4_controls.py'), Path('docs/term-v4-pairs.md')]
    return dict(code={p.as_posix():v2.raw_hash(p) for p in paths},
                parent=parent.specification(phase), pairs={k:list(v) for k,v in PAIRS.items()})


def predict(doc,fit,answers):
    locks = solver.plan(doc,fit)
    trace, pred = {}, {}
    for mode,locked in locks.items():
        usage = Counter()
        def ask(kind,addr):
            p,g = answers.costs[addr][int(kind=='B')]
            usage.update(calls=1,prompt=p,generated=g)
            return (answers.semantic if kind=='S' else answers.boundary)[addr]
        pair, entry = solver.execute(doc,mode,locked,ask)
        if usage['calls'] != 2*len(doc.groups):
            raise ValueError('Different number of checks')
        trace[mode] = entry | dict(usage=usage)
        pred.update({mode+'/'+k:v for k,v in pair.items()})
    return dict(id=doc.uid,pred=pred,trace=trace)


def describe(records):
    output = {}
    for mode in solver.MODES:
        counts = Counter()
        for row in records:
            trace = row['trace'][mode]
            counts.update(trace['usage'])
            counts.update(documents=1, changed=int(row['pred'][mode+'/f1']!=row['pred']['open/f1']))
            for t,o in zip(trace['queries'],row['trace']['open']['queries'],strict=True):
                first,i,pair,u,v = t
                a,b = (i,pair[u]) if first=='S' else (pair[u],i)
                s,r = (u,v) if first=='S' else (v,u)
                if (a==o[1] and s!=o[3]) or (b==o[2][0] and r!=o[4]):
                    raise ValueError('Changed observation')
                if (mode=='sb' and a!=o[1]) or (mode=='bs' and b!=o[2][0]):
                    raise ValueError('Changed first address')
                counts.update(groups=1, branched=int(pair[0]!=pair[1]),
                              different_pair=int((a,b)!=(o[1],o[2][0])), first_s=int(first=='S'))
        output[mode] = counts
    return output


def run(phase):
    folder = source.ROOT/phase
    out = folder/'pairs'
    main = v2.read(folder/'scores.json')
    archive = v2.read(folder/'evidence.json')
    manifest = v2.read(folder/'protocol.json')
    spec = registration(phase)
    if (v2.raw_hash(folder/'protocol.json')!=main['protocol']
            or v2.raw_hash(folder/'evidence.json')!=manifest['cache']
            or any(manifest[k]!=v for k,v in spec['parent'].items())
            or phase!=archive['phase']):
        raise ValueError('Incompatible protocol')
    views,cache = v2.get_inputs()
    n = source.PREFIX if phase=='pilot' else 79
    views = views[:n]
    forms = v2.morphology()
    folds = parent.blocks(views)
    docs = parent.split(Path('data'),'train','ner')[:n]
    if (len(views)!=n or views!=[dict(id=d['id'],tokens=d['tokens']) for d in docs]
            or study.digest(views)!=manifest['inputs'] or folds!=manifest['folds']):
        raise ValueError('Changed inputs')
    v2.save(out/'registration.json',dict(spec=spec,main=v2.raw_hash(folder/'scores.json')))
    gold = [set(map(tuple,d['terms'])) for d in docs]
    names = sorted(set(folds))
    w = score.bootstrap(len(names))[:,[names.index(f) for f in folds]]
    result = dict(phase=phase,documents=n,blocks=len(names),models={},
                  registration=v2.raw_hash(out/'registration.json'))
    all_draws = {}
    for m in source.MODELS:
        if main['rows'][m]!=v2.raw_hash(folder/m/'rows.json'):
            raise ValueError('Changed parent')
        base = v2.read(folder/m/'rows.json')
        data = source.inputs(m,archive,views,cache,forms)
        rows = [None]*n
        for f in names:
            train = [(d,a,y) for (d,a),y,g in zip(data,gold,folds,strict=True) if g!=f]
            fit = model.fit(train)
            for i,(doc,answers) in enumerate(data):
                if folds[i]!=f:
                    continue
                if (base[i]['id']!=doc.uid or list(fit.train_ids)!=base[i]['train_ids']
                        or base[i]['catalog']!=[list(x.span) for x in model.flatten(doc)]):
                    raise ValueError('Different block or catalog')
                row = predict(doc,fit,answers)
                row['pred']['prior/f1'] = base[i]['pred']['prior/f1']
                for spans in row['pred'].values():
                    parent.DocumentTools.from_public(views[i],spans)
                rows[i] = row
        path = out/m/'rows.json'
        v2.save(path,rows)
        stats,dist = {}, {}
        for arm in rows[0]['pred']:
            stats[arm],dist[arm] = measure([r['pred'][arm] for r in rows],gold,w)
        if stats['prior/f1']!=main['models'][m]['scores']['prior/f1']:
            raise ValueError('Bad references')
        result['models'][m] = dict(metrics=stats,diagnostics=describe(rows),rows=v2.raw_hash(path))
        all_draws[m] = dist
        print('COMPUTED',m,flush=True)
    small = source.MODELS[:-1]
    result['means'] = {k:float(np.mean([result['models'][m]['metrics'][k]['micro']
                                        for m in small])) for k in all_draws[small[0]]}
    contrasts = {}
    for key,pair in PAIRS.items():
        terms = list(zip((1,-1,-1,1),pair))
        samples = np.mean([sum(s*all_draws[m][arm] for s,arm in terms) for m in small],axis=0)
        point = sum(s*result['means'][arm] for s,arm in terms)
        contrasts[key] = score.summary(samples,point,len(PAIRS))
    result['effects'] = contrasts
    if registration(phase)!=spec:
        raise ValueError('Source drift')
    v2.save(out/'scores.json',result)
    print('PAIRED',phase,contrasts['sb_f1'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',required=True,choices=('pilot','train'))
    run(parser.parse_args().phase)
