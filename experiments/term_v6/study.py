"""Nested block splits. The example used to learn a route never supplies its own target."""
from collections import Counter
import numpy as np
from experiments.term_v4 import model, study as previous, score
from experiments.term_v4_controls import measure
from experiments.term_v5.run import weights
from . import route, decode, bank

A = 'feedback/open/f1'
F = 'fixed/open/f1'
C = 'feedback/closed/f1'
D = 'fixed/closed/f1'
PRIMARY = dict(agency=(A,F),original=(A,'original/open/f1'),semantic=(A,'v4/semantic'),
               adaptive=(A,'v4/adaptive'))
SECONDARY = dict(expand_fixed=(F,D),expand_feedback=(A,C),agency_closed=(C,D),
                 interaction=(A,F,C,D),second=(A,'first/open/f1'),objective=(A,'feedback/open/map'),
                 agency_map=('feedback/open/map','fixed/open/map'))
KEYS = [m+'/'+c+'/'+d for m in route.MODES for c in ('open','closed') for d in ('map','f1')]
KEYS += ['v4/semantic','v4/adaptive']


def partitions(folds,held):
    remaining = sorted(set(folds)-{held})
    if len(remaining)<2 or held not in folds:
        raise ValueError('Insufficient blocks')
    test = [i for i,f in enumerate(folds) if f==held]
    train = [i for i,f in enumerate(folds) if f!=held]
    parts = [[i for i in train if folds[i] in remaining[b::2]] for b in (0,1)]
    return train,test,parts


def expose(x,plan,semantic,table):
    def lookup(side,pos):
        return table[side][pos-1]
    representations,traces = {},{}
    for mode in route.MODES:
        answers,log = route.follow(x,plan,mode,lookup)
        representations[mode] = decode.represent(x,semantic,answers)
        traces[mode] = log
    n = len(plan)
    f,r = traces['fixed'],traces['feedback']
    if (r!=traces['first'] or len({t['plan'] for t in traces.values()})!=1
        or any(len(t['order'])!=2*n or t['order'][:n]!=r['order'][:n] for t in traces.values())):
        raise ValueError('Intervention drift')
    counts = Counter(groups=n)
    for (s,k),a,old,new in zip(r['order'][:n],plan,f['order'][n:],r['order'][n:],strict=True):
        reply = lookup(s,k)[0]
        if old!=(1-s,a.fixed) or new!=(1-s,reply or a.fixed):
            raise ValueError('Leaked or incorrect address')
        counts['nonempty'] += int(bool(reply))
        counts['switched'] += int(new!=old)
        counts['returned'] += int(bool(reply) and lookup(*new)[0]==k)
    return representations,traces,counts


def diagnostics(pred,cat,y):
    # All comparisons using the reference follow prediction.
    totals = Counter()
    for arm in KEYS:
        spans = list(map(tuple,pred[arm]))
        if (len(set(spans))!=len(spans) or spans!=sorted(spans)
                or any(r>k for (_,r),(k,_) in zip(spans,spans[1:]))):
            raise ValueError('Non-flat prediction')
        new = set(spans)-cat
        if new and ('/closed/' in arm or arm.startswith('v4/')):
            raise ValueError('Escaped closed catalog')
        if arm in (A,F,'original/open/f1','first/open/f1'):
            totals[arm+'_new_tp'] = len(new&y)
            totals[arm+'_new_fp'] = len(new-y)
    for k,(arm,base) in dict(agency=(A,F),expand=(A,C),v4=(A,'v4/semantic')).items():
        a,b = [set(map(tuple,pred[j])) for j in (arm,base)]
        totals[k+'_gain'] = len((a-b)&y)
        totals[k+'_loss'] = len((b-a)&y)
        totals[k+'_fp_added'] = len(a-b-y)
        totals[k+'_fp_removed'] = len(b-a-y)
    return totals


def calculate(public,answers,tables,gold,folds,drafts):
    n = len(public)
    if (not all(len(z)==n for z in (answers,tables,gold,folds,drafts))
            or len({p.doc.uid for p in public})!=n):
        raise ValueError('Unpaired inputs')
    rows = [None]*n
    def appointments(fit_ids,ids):
        if {folds[i] for i in fit_ids}&{folds[i] for i in ids}:
            raise ValueError('Shared block')
        train = [(public[i],gold[i],tables[i]) for i in fit_ids]
        return zip(ids,route.plans(train,[public[i] for i in ids]),strict=True)
    for held in sorted(set(folds)):
        train,test,parts = partitions(folds,held)
        inner = {}
        for fit_ids,ids in (parts,parts[::-1]):
            for i,plan in appointments(fit_ids,ids):
                inner[i] = expose(public[i],plan,answers[i].semantic,tables[i])[0]
        if set(inner)!=set(train):
            raise ValueError('Incomplete training predictions')
        coefs = decode.fit([(inner[i],gold[i]) for i in train])
        prior = model.fit([(public[i].doc,answers[i],gold[i]) for i in train])
        for i,plan in appointments(train,test):
            x = public[i]
            pairs,traces,cnt = expose(x,plan,answers[i].semantic,tables[i])
            pred = {mode+'/'+key:value for mode,state in pairs.items()
                    for key,value in decode.predict(state,coefs).items()}
            original,usage = previous.predict(x.doc,prior,answers[i])
            pred['v4/semantic'] = original['semantic/f1']
            pred['v4/adaptive'] = original['adaptive/f1']
            cnt.update(diagnostics(pred,set(x.catalog),gold[i]))
            cnt.update(candidates=len(x.items),missed_outside=len(gold[i]-set(x.catalog)))
            rows[i] = dict(id=x.doc.uid,fold=held,trained=list(prior.train_ids),plan=list(plan),
                           pred=pred,counts=cnt,queries=traces,drafts=drafts[i],
                           semantic=usage['semantic'],adaptive=usage['adaptive'])
    return rows


def effects(samples,metrics,family):
    small = bank.MODELS[:-1]
    out = {}
    for key,arms in family.items():
        def contrast(d):
            return sum(sign*d[k] for sign,k in zip((1,-1, -1,1),arms))
        z = np.mean([contrast(samples[m]) for m in small],axis=0)
        effect = np.mean([contrast({k:r['micro'] for k,r in metrics[m]['scores'].items()}) for m in small])
        out[key] = score.summary(z,float(effect),len(family))
    return out


def evaluate(rows,gold,folds):
    if set(rows)!=set(bank.MODELS):
        raise ValueError('Require all five models')
    w = weights(folds)
    metrics,samples = {},{}
    for m in bank.MODELS:
        records = rows[m]
        if ([r['fold'] for r in records]!=folds or len(records)!=len(gold)
                or [r['id'] for r in records]!=[r['id'] for r in rows[bank.MODELS[0]]]):
            raise ValueError('Unpaired records')
        usage = {k:Counter() for k in route.MODES}
        counts = Counter()
        for r in records:
            counts.update(r['counts'])
            for mode in route.MODES:
                u = r['queries'][mode]
                base = r['semantic']
                usage[mode].update(calls=2+base['queries']+len(u['order']),
                                   prompt=r['drafts'][0]+base['prompt']+u['prompt'],
                                   generated=r['drafts'][1]+base['generated']+u['generated'])
        if len({v['calls'] for v in usage.values()})!=1:
            raise ValueError('Uneven actions')
        stats,dist = {},{}
        for arm in KEYS:
            stats[arm],dist[arm] = measure([r['pred'][arm] for r in records],gold,w)
        metrics[m] = dict(scores=stats,diagnostics=counts,usage=usage)
        samples[m] = dist
    pri = effects(samples,metrics,PRIMARY)
    sec = effects(samples,metrics,SECONDARY)
    means = {k:float(np.mean([metrics[m]['scores'][k]['micro'] for m in bank.MODELS[:-1]])) for k in KEYS}
    return dict(models=metrics,documents=len(gold),blocks=len(set(folds)),gold=sum(map(len,gold)),
                primary=pri,secondary=sec,means=means,
                pass_quality=all(v['bonferroni95'][0]>0 for v in pri.values()))
