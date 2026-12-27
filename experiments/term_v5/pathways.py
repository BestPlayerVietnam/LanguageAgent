"""Supplementary one-step replacements on the observed read trajectory, never a deployable arm."""
from collections import Counter
import numpy as np
from experiments.term_v4 import source
from . import run, controller as c, history


def probe(table,b,answers,beta,row,y):
    # Reconstruct the frozen route. A different B reply may only change the
    # immediately scored group. Continue along the original memory afterwards.
    hist = history.History(table)
    read = row['trace']['read']['transcript']
    closed = row['trace']['closed']['transcript']
    sets = {k:set(map(tuple,row['pred'][k+'/f1'])) for k in ('read','closed')}
    out,counts,offset = [],Counter(),0
    for i,(page,r,t) in enumerate(zip(table.pages,read,closed,strict=True)):
        x = hist.read(i)
        rule = c.decide(b,i,x@beta,True)
        bit = answers.boundary[offset+rule.address]
        chosen = {page[j][0] for j in rule.f1[bit]}
        out.extend(sorted(chosen))
        universe = {s for s,a,h in page}
        old,new = (sets[k]&universe for k in ('read','closed'))
        changed = rule.address!=r[0]
        if (not changed and chosen!=old) or r[0]!=b.prior[i].address or r[1]!=answers.boundary[offset+r[0]]:
            raise ValueError('Controls diverged')
        if list(b.prior[i].f1[r[1]])!=r[3]:
            raise ValueError('Changed writer')
        counts.update(groups=1,alternatives=int(len(page)>1),different_address=int(changed),
                      direct_only=int(chosen!=old and new==chosen),history_only=int(chosen==old and new!=old),
                      history_undo=int(chosen!=old and new==old),all_distinct=int(len({frozenset(old),frozenset(chosen),frozenset(new)})==3),
                      different_from_probe=int(new!=chosen),final_change=int(new!=old),
                      history_changed_address=int(rule.address!=t[0]),
                      immediate_tp=len(chosen&y)-len(old&y),immediate_fp=len(chosen-y)-len(old-y),
                      downstream_tp=len(new&y)-len(chosen&y),downstream_fp=len(new-y)-len(chosen-y))
        hist.append(i,r[3])
        offset += len(page)
    return out,counts


def work(task):
    name,phase = task
    out = run.ROOT/phase
    scores = run.v2.read(out/'scores.json')
    path = out/name/'rows.json'
    if run.v2.raw_hash(path)!=scores['models'][name]['sha256']:
        raise ValueError('Parent drift')
    meta = run.v2.read(path)
    views,data,tables,refs,folds,gold = run.paired(name,phase)
    totals,seq = Counter(),[None]*len(views)
    for f in sorted(set(folds)):
        fit = run.learn.fitted(data,gold,[j for j,k in enumerate(folds) if k!=f])
        beta = np.asarray(meta['fits'][f]['coef'])
        for i,k in enumerate(folds):
            if k!=f:
                continue
            doc,ans = data[i]
            b = c.base(doc,fit,ans.semantic)
            seq[i],events = probe(tables[i],b,ans,beta,meta['rows'][i],gold[i])
            totals.update(events)
    quality,draws = run.measure(seq,gold,run.weights(folds))
    ref = scores['models'][name]['scores']
    for k in ('tp','fp'):
        if (quality[k]-ref['read/f1'][k]!=totals['immediate_'+k]
                or ref['closed/f1'][k]-quality[k]!=totals['downstream_'+k]):
            raise ValueError('Inconsistent effects')
    return name,dict(counts=totals,quality=quality)


def aggregate(data,keys):
    total = Counter()
    for m in keys:
        # Counter addition discards nonpositive changes.
        total.update(data[m]['counts'])
    return total


def calculate(phase,workers):
    out = run.ROOT/phase
    data = run.jobs([(name,phase) for name in source.MODELS],work,workers)
    keys = source.MODELS[:-1]
    result = dict(parent=run.v2.raw_hash(out/'scores.json'),models=data,
                  counts=aggregate(data,keys),
                  micro=float(np.mean([data[m]['quality']['micro'] for m in keys])))
    run.v2.save(out/'pathways.json',result)
    print('PROBE',result['micro'],result['counts'],flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',required=True,choices=('pilot','train'))
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    calculate(args.phase,args.workers)
