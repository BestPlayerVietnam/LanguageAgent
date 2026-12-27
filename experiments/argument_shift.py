"""Exploratory paired analysis of saved decisions. Never contact a model."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

from .proof_recompute import cases_at


ROLES = ('direct', 'review', 'blind', 'numbers', 'arguments', 'quote', 'verified')
GROUPS = ('same_link', 'different_links', 'one_zero', 'two_zeros')
LABELS = ('correct', 'false_link', 'false_new', 'wrong_link')
METRICS = ('zero', 'accuracy', 'blind_direct', 'verified_vote_zero', 'verified_vote_accuracy')


def expected_thirds(ids, values):
    """The three votes yield one winner or three tied winners."""
    votes = [ids[r] for r in ROLES[:3]]
    if len(set(votes)) == 3:
        return sum(values[r] for r in ROLES[:3])
    return 3 * next(values[r] for r in ROLES[:3] if votes.count(ids[r]) > 1)


def vote_bounds(ids, hits):
    """Extrema among the tied winning IDs, for sensitivity analysis only."""
    counts = Counter(ids[k] for k in ROLES[:3])
    winners = {ids[k]: hits[k] for k in ROLES[:3] if counts[ids[k]] == max(counts.values())}
    return dict(ties=int(len(winners) > 1),
                zero_min=int(set(winners) == {0}), zero_max=int(0 in winners),
                correct_min=min(winners.values()), correct_max=max(winners.values()))


def label(first, answer, correct):
    """Wiseman et al. (2015), §3.2. No cost weights or learned decisions."""
    if answer < 0 or (first and correct != (answer == 0)) or (correct and not first and answer == 0):
        raise ValueError('Inconsistent answer and reference')
    if correct:
        return 'correct'
    if first:
        return 'false_link'
    return 'false_new' if answer == 0 else 'wrong_link'


def group(a, b):
    if not a or not b:
        return 'one_zero' if a or b else 'two_zeros'
    return 'same_link' if a == b else 'different_links'


def decode(case):
    if any(case[r]['error'] or case[r]['correct'] not in {'0', '1'} for r in ROLES):
        raise ValueError('This decomposition requires all observed decisions to be valid')
    first = bool(int(case['direct']['new']))
    answers = {k: int(case[k]['answer']) for k in ROLES}
    hits = {k: int(case[k]['correct']) for k in ROLES}
    classes = {k: label(first, answers[k], hits[k]) for k in ROLES}
    for a in ROLES:
        for b in ROLES:
            if answers[a] == answers[b] and hits[a] != hits[b]:
                raise ValueError('Equal answers received different scores')
    return first, group(answers['direct'], answers['review']), answers, hits, classes


def summary(items):
    out = dict(n=len(items), first=sum(r[0] for r in items))
    for k in ROLES:
        counts = Counter(r[4][k] for r in items)
        out[k] = {s: counts[s] for s in LABELS}
        out[k]['zero'] = sum(r[2][k] == 0 for r in items)
    out['vote_thirds'] = {
        name: sum(expected_thirds(ids, {k: int(labels[k] == name) for k in ROLES[:3]})
                  for _, _, ids, _, labels in items)
        for name in LABELS}
    assert sum(out['vote_thirds'].values()) == 3 * len(items)
    out['vote_thirds']['zero'] = sum(
        expected_thirds(ids, {k: int(ids[k] == 0) for k in ROLES[:3]})
        for _, _, ids, _, _ in items)
    limits = Counter(dict.fromkeys(('ties', 'zero_min', 'zero_max', 'correct_min', 'correct_max'), 0))
    for _, _, ids, hits, _ in items:
        limits.update(vote_bounds(ids, hits))
    out['vote_bounds'] = dict(limits)
    for field in ('zero', 'correct'):
        assert 3 * limits[field + '_min'] <= out['vote_thirds'][field] <= 3 * limits[field + '_max']
    transitions = {direction: Counter() for direction in ('to_zero', 'from_zero', 'link_change', 'unchanged')}
    for first, _, ids, hits, _ in items:
        old, new = ids['numbers'], ids['arguments']
        direction = ('unchanged' if old == new else 'to_zero' if not new else
                     'from_zero' if not old else 'link_change')
        delta = hits['arguments'] - hits['numbers']
        transitions[direction][{0: 'neutral', 1: 'gain', -1: 'loss'}[delta]] += 1
    for direction, counts in transitions.items():
        out[direction] = {k: counts[k] for k in ('gain', 'loss', 'neutral')}
        out[direction]['n'] = sum(counts.values())
    a, b = out['numbers'], out['arguments']
    assert b['zero'] - a['zero'] == out['to_zero']['n'] - out['from_zero']['n']
    assert b['correct'] - a['correct'] == sum(c['gain'] - c['loss'] for c in transitions.values())
    assert b['correct'] - a['correct'] == sum(a[k] - b[k] for k in LABELS[1:])
    return out


def subsets(rows):
    out = {'all': summary(rows)}
    for key in GROUPS:
        out[key] = summary([r for r in rows if r[1] == key])
    out['both_links'] = summary([r for r in rows if r[1] in GROUPS[:2]])
    for first, name in [(True, 'first'), (False, 'repeated')]:
        out[name] = summary([r for r in rows if r[0] == first])
    return out


def paired(rows, docs, seed):
    """Cluster resampling of paired indicator differences, with the protocol's seeds."""
    if len(rows) != len(docs) or set(Counter(docs).values()) != {4}:
        raise ValueError('Expected exactly four targets per document')
    names = sorted(set(docs))
    indices = {name: i for i, name in enumerate(names)}
    m = len(names)
    sums = np.zeros((m, len(METRICS)), dtype=np.int64)
    for (_, _, ids, hits, _), doc in zip(rows, docs, strict=True):
        sums[indices[doc]] += [
            int(ids['arguments'] == 0) - int(ids['numbers'] == 0),
            hits['arguments'] - hits['numbers'],
            hits['blind'] - hits['direct'],
            3 * int(ids['verified'] == 0) - expected_thirds(ids, {k: int(ids[k] == 0) for k in ROLES[:3]}),
            3 * hits['verified'] - expected_thirds(ids, hits),
        ]
    draws = np.random.default_rng(seed).choice(m, size=(50000, m))
    weights = np.zeros((50000, m), dtype=np.int32)
    np.add.at(weights, (np.arange(50000)[:, None], draws), 1)
    return sums, weights @ sums


def intervals(sums, boot):
    out = {}
    n = 4 * len(sums)
    for j, key in enumerate(METRICS):
        x = sums[:, j]
        denominator = 3 * n if key.startswith('verified_vote_') else n
        out[key] = dict(pp=float(100 * x.sum() / denominator),
                        ci=np.quantile(100 * boot[:, j] / denominator, [.025, .975]).tolist(),
                        positive=int((x > 0).sum()), negative=int((x < 0).sum()),
                        unchanged=int((x == 0).sum()))
    return out


def analyze(run):
    data = cases_at(run, 'main')
    results = {}
    parts, groups, replicas = [], [], []
    for j, corpus in enumerate(('rucoco', 'gum')):
        keys = sorted(k for k in data if k[0] == corpus)
        if len(keys) != 480:
            raise ValueError('Unexpected external sample')
        rows = [decode(data[k]) for k in keys]
        sums, boot = paired(rows, [k[1] for k in keys], 42 + j)
        results[corpus] = subsets(rows) | {'intervals': intervals(sums, boot)}
        parts.extend(rows)
        groups.append(sums)
        replicas.append(boot)
    results['external'] = subsets(parts) | {
        'intervals': intervals(np.vstack(groups), replicas[0] + replicas[1])}
    return results


def main(run):
    result = analyze(run)
    (run / 'shift.json').write_bytes((json.dumps(result, indent=2) + '\n').encode())
    for k, data in result.items():
        print(k, data['intervals'])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
