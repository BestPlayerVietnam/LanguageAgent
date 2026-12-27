"""Descriptive, matched comparisons to the fixed, larger direct-answer baseline."""
import argparse
import json
from pathlib import Path
import numpy as np

from experiments.ascend_boundaries import ROOT, MODELS, get_inputs, write
from experiments.ascend_extension import EXTRA
from experiments.boundaries_score import audit, f1
from languageagent.corpus import split


def counts(rows, docs, arm):
    vals = []
    for row, doc in zip(rows, docs, strict=True):
        assert row['id'] == doc['id']
        truth = set(map(tuple, doc['terms']))
        pred = set(map(tuple, row['pred'].get(arm, [])))
        vals.append((len(pred & truth), len(pred - truth), len(truth - pred)))
    return np.array(vals, dtype=np.int64)


def intervals(lhs, rhs, w):
    delta = f1(w @ lhs) - f1(w @ rhs)
    return dict(delta=float(f1(lhs.sum(0))-f1(rhs.sum(0))),
                ci95=np.quantile(delta, [.025, .975]).tolist())


def compute(rows, docs, w):
    big = counts(rows[EXTRA[1]], docs, 'direct')
    result = {}
    for model in (*MODELS, EXTRA[0]):
        own = rows[model]
        direct = counts(own, docs, 'direct')
        chosen = counts(own, docs, 'chosen')
        random = counts(own, docs, 'random')
        result[model] = dict(
            direct_minus_large=intervals(direct, big, w),
            chosen_minus_large=intervals(chosen, big, w),
            chosen_minus_direct=intervals(chosen, direct, w),
            chosen_minus_random=intervals(chosen, random, w))
    return dict(reference=EXTRA[1], reference_f1=float(f1(big.sum(0))), pairs=result)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('--small-series', choices=('p01','p03'), default='p01')
    small = parser.parse_args().small_series
    views, cache = get_inputs()
    runs = {}
    for series, names in [(small, MODELS), ('p02', EXTRA)]:
        path = ROOT / series
        scored = json.loads((path/'scores.json').read_bytes())
        assert scored['documents'] == len(views)
        for name in names:
            rows, usage = audit(path/name, views, cache, extension=(series == 'p02'))
            assert usage == scored['models'][name]['usage']
            runs[name] = rows
    docs = split(Path('data'), 'train', 'ner')
    assert [dict(id=d['id'],tokens=d['tokens']) for d in docs] == views
    n = len(views)
    w = np.zeros((10000, n), dtype=np.int64)
    rng = np.random.default_rng(42)
    np.add.at(w, (np.arange(10000)[:,None], rng.integers(n,size=w.shape)), 1)
    summary = compute(runs, docs, w)
    out = ROOT/f'{small}-p02.json'
    if out.exists():
        assert json.loads(out.read_bytes()) == summary
    else:
        write(out, summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
