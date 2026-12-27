"""Descriptive coverage ceilings. No predictions, model calls or access to held-out splits."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from experiments.term_decision_audit import run as audit

v2 = audit.v2


def match(missing,groups,accept):
    """At most one distinct missing reference per distinct component."""
    if not groups or not missing:
        return 0
    matrix = csr_matrix([[any(accept(x,y) for y in g) for g in groups] for x in sorted(missing)],
                        dtype=bool)
    return int(np.sum(maximum_bipartite_matching(matrix,perm_type='column')>=0))


def overlap(x,y):
    return x[0]<y[1] and y[0]<x[1]


def counts(groups,gold,direct,rich):
    catalog = {x for g in groups for x in g}
    missing = gold-catalog
    def either(x,y):
        return x[0]==y[0] or x[1]==y[1]
    result = Counter(missing=len(missing),groups=len(groups))
    result['same_left'] = match(missing,groups,lambda x,y:x[0]==y[0])
    result['same_right'] = match(missing,groups,lambda x,y:x[1]==y[1])
    result['one_end'] = match(missing,groups,either)
    result['any_overlap'] = match(missing,groups,overlap)
    result['reachable'] = sum(any(overlap(x,y) for y in catalog) for x in missing)
    for k,s in [('direct',direct),('rich',rich),('either',direct|rich)]:
        extra = s-catalog
        result[k+'_true'] = len(extra & gold)
        result[k+'_false'] = len(extra - gold)
        result[k+'_assignable'] = match(extra & gold,groups,overlap)
        result[k+'_same_end'] = match(extra & gold,groups,either)
    return result


def estimate():
    if v2.raw_hash(audit.ROOT/'pilot'/'scores.json')!=v2.raw_hash(Path('docs/term-decision-pilot.json')):
        raise ValueError('Different audit')
    view,_,_,_,_,gold = audit.pilot.inputs('pilot')
    report = v2.read(audit.ROOT/'pilot'/'scores.json')
    results = {}
    raw = {}
    for model in audit.source.MODELS:
        _,data,_,refs,_,_ = audit.pilot.paired(model,'pilot')
        z = Counter()
        for i,(v,(doc,_),y,row) in enumerate(zip(view,data,gold,refs,strict=True)):
            p = v2.PARENT/model/'rows'/f'{i:03d}.json'
            item = v2.read(p)
            raw[p.as_posix()] = v2.raw_hash(p)
            if (v['id']!=doc.uid or doc.uid!=item['id'] or item['failed']
                    or any(len(item['refs'][t])!=1 for t in ('direct','rich'))):
                raise ValueError('Invalid source')
            groups = [[x.span for x in g] for g in doc.groups]
            observed = counts(groups,y,*(set(map(tuple,item['pred'][t])) for t in ('direct','rich')))
            if len(y-set(map(tuple,row['catalog'])))!=observed['missing']:
                raise ValueError('Inconsistent coverage')
            z.update(observed)
        ref = report['models'][model]['opportunity']
        if (z['missing'],z['groups'],z['reachable'])!=(ref['missing'],ref['groups'],ref['overlap']):
            raise ValueError('Different opportunity')
        results[model] = z
    return dict(models=results,small=sum((results[m] for m in audit.source.MODELS[:-1]),Counter()),
                upstream=report['signed'],base_rows=audit.study.digest(raw))


if __name__=='__main__':
    print(json.dumps(estimate(),sort_keys=True,indent=2))
