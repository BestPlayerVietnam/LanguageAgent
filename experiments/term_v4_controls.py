"""Supplementary controls outside the sealed V4 registration. Train only."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from .term_v2.spans import catalog
from .term_v4 import model, run, score, source, study
from .term_v4.policy import Graph, solve

v2 = source.v2
PAIRS = {
    'adaptive_vs_klan': (score.A, 'klan/f1'),
    'semantic_vs_klan': ('semantic/f1', 'klan/f1'),
    'drafts_added_to_klan': ('prior/f1', 'klan/f1'),
    'klan_added_to_drafts': ('prior/f1', 'drafts/f1'),
    'adaptive_vs_drafts': (score.A, 'drafts/f1'),
    'adaptive_vs_27b_rich': (score.A, 'large_rich'),
}


def fit_static(train):
    """Same supervised CRF objective as V4 without observing any S/B channel."""
    ids = tuple(doc.uid for doc, _ in train)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Empty or duplicated training inputs')
    index, vals, rr, cc, labels, spans = {}, [], [], [], [], []
    offset = 0
    for doc, gold in train:
        ordered = sorted(gold)
        if any(b > c for (_, b), (c, _) in zip(ordered, ordered[1:])):
            raise ValueError('Non-flat gold')
        for x in model.flatten(doc):
            for name, val in model.features(x, 'full').items():
                rr.append(len(labels))
                cc.append(index.setdefault(name, len(index)))
                vals.append(val)
            labels.append(int(x.span in gold))
            spans.append((offset+x.span[0], offset+x.span[1]))
        offset = max((z[1] for z in spans), default=offset)
    if not labels:
        raise ValueError('Empty training catalog')
    graph = Graph(spans)
    design = csr_matrix((vals, (rr, cc)), shape=(len(labels), len(index)))
    y = np.asarray(labels, float)

    def loss(w):
        logits = design @ w
        z, mu = graph.partition(logits.tolist())
        return z - y@logits + .5*(w@w), design.T @ (np.asarray(mu)-y) + w

    result = minimize(loss, np.zeros(len(index)), method='L-BFGS-B', jac=True,
                      options={'ftol': 1e-12, 'gtol': 1e-7})
    if not result.success or not np.isfinite(result.fun):
        raise ArithmeticError(str(result.message))
    return model.Fit('full', {k:float(result.x[i]) for k,i in index.items()}, {}, ids)


def static(docs, gold, folds):
    if len(set(folds)) < 2 or len(docs) != len(gold) or len(folds) != len(docs):
        raise ValueError('Unpaired controls')
    predictions = [{} for d in docs]
    for fold in sorted(set(folds)):
        fitted = fit_static([(doc, y) for doc,y,f in zip(docs,gold,folds,strict=True) if f != fold])
        for i, doc in enumerate(docs):
            if folds[i] == fold:
                plans, ratio = solve(fitted.problems(doc), (None,)*len(doc.groups))
                result, used = study.select(doc, study.commit(doc.uid, plans, ratio), None)
                if used:
                    raise ValueError('Unexpected check')
                predictions[i] = result
    return predictions


def controller(rows, gold):
    counts = Counter()
    for r, y in zip(rows, gold, strict=True):
        first, second = (r['trace']['full'][k] for k in ('fixed', 'adaptive'))
        if first['queries'] != second['queries'] or second['ratio']+1e-9 < first['ratio']:
            raise ValueError('Unpaired plans')
        old, new = (set(map(tuple, r['pred'][k])) for k in (score.F, score.A))
        counts.update(documents=1, changed_doc=int(old != new),
                      added_tp=len((new-old)&y), lost_tp=len((old-new)&y),
                      added_fp=len((new-old)-y), removed_fp=len((old-new)-y))
        offset = 0
        for n,i,j,b,c in zip(r['sizes'],first['targets'],second['targets'],
                             first['answers'],second['answers'],strict=True):
            group = set(map(tuple, r['catalog'][offset:offset+n]))
            if len(group) != n or not (0 <= i < n and 0 <= j < n) or (i == j and b != c):
                raise ValueError('Invalid question trace')
            offset += n
            changed = old & group != new & group
            counts.update(groups=1, alternatives=int(n > 1), moved=int(i != j),
                          moved_different_bit=int(b != c), moved_changed=int(changed and i != j),
                          moved_changed_different_bit=int(changed and b != c),
                          same_changed=int(changed and i == j))
        if offset != len(r['catalog']):
            raise ValueError('Incomplete trace')
    return counts


def measure(pred, gold, w):
    matrix = []
    for spans, y in zip(pred, gold, strict=True):
        p = set(map(tuple, spans))
        if len(p) != len(spans):
            raise ValueError('Duplicate span')
        matrix.append([len(p & y), len(p-y), len(y-p)])
    x = np.asarray(matrix, dtype=np.int64)
    tp, fp, fn = map(int, x.sum(0))
    return dict(micro=float(score.f1(x.sum(0))), tp=tp, fp=fp, fn=fn), score.f1(w @ x)


def calculate(phase):
    folder = source.ROOT/phase
    read = lambda k:v2.read(folder/k)
    manifest, archive, main = map(read, ['protocol.json', 'evidence.json', 'scores.json'])
    if (phase not in ('pilot','train') or manifest['phase'] != phase or archive['phase'] != phase
            or manifest['code'] != run.files() or manifest['cache'] != v2.raw_hash(folder/'evidence.json')
            or main['protocol'] != v2.raw_hash(folder/'protocol.json')):
        raise ValueError('Different study')
    views, cache = v2.get_inputs()
    n = source.PREFIX if phase == 'pilot' else 79
    views = views[:n]
    forms = v2.morphology()
    folds = run.blocks(views)
    docs = run.split(Path('data'), 'train', 'ner')[:n]
    if (views != [dict(id=d['id'],tokens=d['tokens']) for d in docs] or len(views) != n
            or folds != manifest['folds'] or study.digest(views) != manifest['inputs']):
        raise ValueError('Unexpected inputs')
    gold = [set(map(tuple, d['terms'])) for d in docs]
    names = sorted(set(folds))
    w = score.bootstrap(len(names))[:,[names.index(x) for x in folds]]
    static_k = [model.public(v, catalog(v, [], [], cache[v['id']]['spans']), forms) for v in views]
    k = static(static_k, gold, folds)
    output = dict(phase=phase, documents=n, blocks=len(names), main=v2.raw_hash(folder/'scores.json'),
                  code=v2.raw_hash(Path('experiments/term_v4_controls.py')), models={},
                  klan_candidates=sum(len(model.flatten(d)) for d in static_k),
                  klan_reachable=sum(len({x.span for x in model.flatten(d)} & y)
                                     for d,y in zip(static_k,gold,strict=True)))
    small = source.MODELS[:-1]
    total = Counter()
    all_draws = {}
    large = read(source.MODELS[-1]+'/rows.json')
    for name in source.MODELS:
        if main['rows'][name] != v2.raw_hash(folder/name/'rows.json'):
            raise ValueError('Changed rows')
        rows = read(name+'/rows.json')
        data = [d for d,_ in source.inputs(name, archive, views, cache, forms)]
        drafts = []
        for v,d,r in zip(views,data,rows,strict=True):
            items = model.flatten(d)
            if r['id'] != d.uid or r['catalog'] != [list(x.span) for x in items]:
                raise ValueError('Unexpected catalog')
            panels = catalog(v, [x.span for x in items if 'A' in x.source],
                             [x.span for x in items if 'B' in x.source], [])
            drafts.append(model.public(v, panels, forms))
        check = static(data, gold, folds)
        for r,p in zip(rows,check,strict=True):
            if any(r['pred']['prior/'+key] != p[key] for key in ('map','f1')):
                raise ValueError('Static estimator differs from main study')
        ab = static(drafts, gold, folds)
        arms = {'klan/'+key:[p[key] for p in k] for key in ('map','f1')}
        arms.update({'drafts/'+key:[p[key] for p in ab] for key in ('map','f1')})
        arms.update({key:[r['pred'][key] for r in rows] for key in (score.A, 'semantic/f1', 'prior/f1')})
        arms['large_rich'] = [r['pred']['v1_rich'] for r in large]
        metrics, draws = {}, {}
        for arm, seq in arms.items():
            metrics[arm], draws[arm] = measure(seq, gold, w)
            if arm in main['models'][name]['scores'] and metrics[arm] != main['models'][name]['scores'][arm]:
                raise ValueError('Scoring mismatch')
        counts = controller(rows, gold)
        if name in small:
            total.update(counts)
        all_draws[name] = draws
        output['models'][name] = dict(metrics=metrics, trace=counts, drafts=study.digest(ab))
        print('CHECKED', name, flush=True)
    output['trace'] = total
    output['means'] = {key:float(np.mean([output['models'][m]['metrics'][key]['micro']
                                          for m in small])) for key in arms}
    output['effects'] = {}
    for key, (a,b) in PAIRS.items():
        sampled = np.mean([all_draws[m][a]-all_draws[m][b] for m in small], axis=0)
        output['effects'][key] = score.summary(sampled, output['means'][a]-output['means'][b], len(PAIRS))
    output['klan'] = study.digest(k)
    return output


def main(phase):
    output = calculate(phase)
    path = source.ROOT/phase/'controls.json'
    if path.exists():
        if v2.read(path) != output:
            raise ValueError('Different control results already exist')
    else:
        v2.save(path, output)
    print(output['means'], output['trace'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',required=True,choices=('pilot','train'))
    main(parser.parse_args().phase)
