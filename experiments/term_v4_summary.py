"""Audit aggregate differences across V4 and the exploratory two-check trial."""
import argparse
from collections import Counter
import json
import numpy as np
from experiments.term_v4 import run, score, source
from experiments.term_v4_controls import measure
from experiments.term_pairs import run as pairs

v2 = source.v2


def report(phase):
    folder = source.ROOT/phase
    main = v2.read(folder/'scores.json')
    extra = v2.read(folder/'controls.json')
    pair = v2.read(folder/'pairs/scores.json')
    reg = v2.read(folder/'pairs/registration.json')
    spec = v2.read(folder/'protocol.json')
    if (spec['code'] != run.files() or extra['main'] != reg['main']
            or v2.raw_hash(folder/'scores.json') != extra['main']
            or main['protocol'] != v2.raw_hash(folder/'protocol.json')
            or pair['registration'] != v2.raw_hash(folder/'pairs/registration.json')
            or reg['spec'] != pairs.registration(phase)
            or extra['code'] != reg['spec']['code']['experiments/term_v4_controls.py']):
        raise ValueError('Unpaired or changed reports')
    n = main['documents']
    docs = run.split(run.Path('data'),'train','ner')[:n]
    gold = [set(map(tuple,d['terms'])) for d in docs]
    blocks = run.blocks(docs)
    if blocks != spec['folds'] or n != (source.PREFIX if phase=='pilot' else 79):
        raise ValueError('Changed documents')
    names = sorted(set(blocks))
    w = score.bootstrap(len(names))[:,[names.index(t) for t in blocks]]
    draws = []
    cost = {k:Counter() for k in ('open','adaptive','semantic')}
    sparse = Counter()
    for m in source.MODELS:
        if (v2.raw_hash(folder/'pairs'/m/'rows.json')!=pair['models'][m]['rows']
                or v2.raw_hash(folder/m/'rows.json')!=main['rows'][m]):
            raise ValueError('Changed trajectories')
        if m not in source.MODELS[:-1]:
            continue
        base = v2.read(folder/m/'rows.json')
        branch = v2.read(folder/'pairs'/m/'rows.json')
        usage = pair['models'][m]['diagnostics']['open']
        for k in ('calls','prompt','generated'):
            cost['open'][k] += usage[k]
        for k in ('adaptive','semantic'):
            cost[k].update(main['models'][m]['usage'][k])
        for a,b,d in zip(base,branch,docs,strict=True):
            if a['id']!=d['id'] or b['id']!=a['id'] or a['pred']['prior/f1']!=b['pred']['prior/f1']:
                raise ValueError('Changed inputs')
            cost['open'].update(calls=2,prompt=a['draft_cost'][0],generated=a['draft_cost'][1])
            y = set(map(tuple,d['terms']))
            old = set(map(tuple,a['pred']['prior/f1']))
            new = set(map(tuple,b['pred']['open/f1']))
            sparse.update(added_tp=len((new-old)&y),lost_tp=len((old-new)&y),
                          added_fp=len((new-old)-y),removed_fp=len((old-new)-y))
        _,u = measure([r['pred']['open/f1'] for r in branch],gold,w)
        _,v = measure([r['pred'][score.A] for r in base],gold,w)
        draws.append(u-v)
    point = pair['means']['open/f1']-main['means'][score.A]
    return dict(phase=phase,documents=n,blocks=len(names),small=list(source.MODELS[:-1]),
                exploratory_open_vs_adaptive=score.summary(np.mean(draws,axis=0),point,1),
                open_updates_to_prior=sparse,logical_usage_including_drafts=cost,
                sha256={k:v2.raw_hash(folder/k) for k in
                        ('scores.json','controls.json','pairs/scores.json')})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',required=True,choices=('pilot','train'))
    print(json.dumps(report(parser.parse_args().phase), indent=2))
