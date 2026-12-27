"""Additional same-history intervention. Only the current B question may change."""
import numpy as np
from experiments.term_v4 import policy, study
from . import controller as c, history, run

FAMILIES = {'additional':{
    'local_address':('react/f1','hold/f1'), 'local_address_map':('react/map','hold/map'),
    'write_in_closed':('closed/f1','react/f1'),
    'address_x_write':('closed/f1','read/f1','react/f1','hold/f1')}}


def lock(table,b,beta):
    # No boundary answer is accessible. Both schedules and both sets of actions
    # are committed before either arm's first B reply is opened.
    hist = history.History(table)
    plans = {'hold':[],'react':[]}
    for i,page in enumerate(table.pages):
        shift = hist.read(i)@beta
        for arm in plans:
            plans[arm].append(c.decide(b,i,shift,arm=='react'))
        writer = c.writer_plan(b,i,b.prior[i],True)
        if writer[0]!=writer[1]:
            raise ValueError('History depends on answer')
        hist.append(i,writer[0])
    return {k:study.commit(table.uid,tuple(v),b.ratio) for k,v in plans.items()}


def apply(doc,plans,answers):
    pred,trace = {},{}
    for arm,plan in plans.items():
        p,calls = study.select(doc,plan,answers.boundary.__getitem__)
        if len(calls)!=len(doc.groups):
            raise ValueError('Changed budget')
        trace[arm] = dict(plan=plan.signature,calls=calls,
                          prompt=sum(answers.costs[j][1][0] for j,b in calls),
                          generated=sum(answers.costs[j][1][1] for j,b in calls))
        pred.update({arm+'/'+k:v for k,v in p.items()})
    return pred,trace


def work(task):
    name,phase = task
    out = run.ROOT/phase
    path = out/name/'rows.json'
    if run.v2.read(out/'scores.json')['models'][name]['sha256']!=run.v2.raw_hash(path):
        raise ValueError('Unverified parent')
    obj = run.v2.read(path)
    views,data,tables,refs,folds,gold = run.paired(name,phase)
    rows = [None]*len(views)
    for f in sorted(set(folds)):
        fit = run.learn.fitted(data,gold,[j for j,k in enumerate(folds) if k!=f])
        beta = np.asarray(obj['fits'][f]['coef'])
        for i,k in enumerate(folds):
            if k!=f:
                continue
            doc,ans = data[i]
            b = c.base(doc,fit,ans.semantic)
            plans = lock(tables[i],b,beta)
            pred,trace = apply(doc,plans,ans)
            old = obj['rows'][i]
            for d in ('map','f1'):
                if pred['hold/'+d]!=old['pred']['blind_write/'+d]:
                    raise ValueError('Different blind-write reference')
            pred.update({arm:old['pred'][arm] for arm in ('read/f1','closed/f1')})
            rows[i] = dict(id=doc.uid,pred=pred,trace=trace)
    target = out/name/'stable.json'
    run.v2.save(target,rows)
    return name,run.v2.raw_hash(target)


def calculate(phase,workers):
    out = run.ROOT/phase
    inputs = run.inputs(phase)
    folds,gold = inputs[-2:]
    w = run.weights(folds)
    hashes = run.jobs([(name,phase) for name in run.MODELS],work,workers)
    stats,draws,usage = {},{},{}
    for m in run.MODELS:
        path = out/m/'stable.json'
        if hashes[m]!=run.v2.raw_hash(path):
            raise ValueError('Changed rows')
        records = run.v2.read(path)
        stats[m],draws[m] = {},{}
        for arm in records[0]['pred']:
            result,boot = run.measure([r['pred'][arm] for r in records],gold,w)
            stats[m][arm] = result['micro']
            draws[m][arm] = boot
        usage[m] = dict(changed=sum(a[0]!=b[0] for r in records for a,b in
                        zip(r['trace']['hold']['calls'],r['trace']['react']['calls'],strict=True)),
                        groups=sum(len(r['trace']['hold']['calls']) for r in records))
    means,effects = run.compare(stats,draws,FAMILIES)
    result = dict(parent=run.v2.raw_hash(out/'scores.json'),models=stats,usage=usage,rows=hashes,
                  means=means,effects=effects)
    run.v2.save(out/'stable.json',result)
    print('STABLE',effects['local_address'],flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',required=True,choices=('pilot','train'))
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    calculate(args.phase,args.workers)
