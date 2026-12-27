"""Post-hoc accounting by full-document identity groups. Never used in inference."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from .proof_audit import gum_reverse, native, sha
from .proof_recompute import cases_at


CORPORA = ('rucoco', 'gum')
TYPES = ('only', 'first_of_many', 'later')
HEADER = ('dataset', 'doc', 'target', 'size', 'inclusion')


def group_type(size, first):
    if size < 1 or (size == 1 and not first):
        raise ValueError('Inconsistent identity group size and first-mention label')
    return ('only' if size == 1 else 'first_of_many') if first else 'later'


def index_mentions(mentions, includes, targets):
    # The native parser sorts spans by start and then by end in the WHOLE document.
    ids = [k for a, b, k in mentions]
    sizes = Counter(ids)
    involved = {i for i, refs in enumerate(includes) if refs}
    involved.update(k for refs in includes for k in refs)
    for t in targets:
        if not 1 < t <= len(ids):
            raise ValueError('Unexpected target')
        k = ids[t-1]
        yield t, sizes[k], int(k in involved), k not in ids[:t-1]


def from_sources(run, external, cases):
    docs = json.loads((run/'lock.json').read_bytes())['docs']
    rows = {}
    with ZipFile(external/'rucoco-v1.zip') as archive:
        files = {Path(f).stem: f for f in archive.namelist() if f.endswith('.json')}
        for doc_id, meta in sorted(docs.items()):
            ds, name = doc_id.split('/')
            if ds not in CORPORA:
                continue
            if ds == 'rucoco':
                raw = archive.read(files[name])
                includes = json.loads(raw.decode('utf-8-sig'))['includes']
                _, mentions, _ = native(raw)
            else:
                raw = (external/'gum/coref/gum/conll'/(name+'.conll')).read_bytes()
                includes = []
                _, mentions, _ = gum_reverse(raw)
            if sha(raw) != meta['sha256']:
                raise ValueError(f'Changed source: {doc_id}')
            for t, size, inc, first in index_mentions(mentions, includes, meta['main']):
                key = (ds, name, t)
                if int(cases[key]['direct']['new']) != first:
                    raise ValueError(f'Wrong first-mention status: {key}')
                rows[key] = (size, inc)
    return rows


def read_groups(file):
    rows = {}
    with file.open(encoding='utf8', newline='') as src:
        reader = csv.reader(src)
        if tuple(next(reader)) != HEADER:
            raise ValueError('Wrong group metadata header')
        for ds, doc, t, size, inc in reader:
            key = (ds, doc, int(t))
            if key in rows or inc not in ('0', '1') or (ds == 'gum' and inc != '0'):
                raise ValueError(f'Invalid or duplicate record: {key}')
            rows[key] = (int(size), int(inc))
    return rows


def summarize(cases, groups):
    keys = {k for k in cases if k[0] in CORPORA}
    if set(groups) != keys:
        raise ValueError('Metadata must match all external positions and no others')
    output = {}
    for ds in (*CORPORA, 'external'):
        out = {name: Counter() for name in (*TYPES, 'multiple', 'all')}
        for key in sorted(keys):
            if ds != 'external' and key[0] != ds:
                continue
            row = cases[key]
            size, inc = groups[key]
            kind = group_type(size, int(row['direct']['new']))
            metrics = dict(n=1, inclusion=inc, vote_thirds=round(3 * float(row['vote']['correct'])))
            for role in ('numbers', 'arguments', 'verified'):
                metrics[role] = int(row[role]['correct'])
                metrics[role+'_zero'] = int(row[role]['answer'] == '0')
            metrics['delta'] = metrics['arguments'] - metrics['numbers']
            metrics['gains'] = int(metrics['delta'] == 1)
            metrics['losses'] = int(metrics['delta'] == -1)
            metrics['changed'] = int(row['numbers']['answer'] != row['arguments']['answer'])
            for name in (kind, 'all'):
                out[name].update(metrics)
            if kind != 'only':
                out['multiple'].update(metrics)
        for metric in out['all']:
            assert sum(out[name][metric] for name in TYPES) == out['all'][metric]
            assert out['only'][metric] + out['multiple'][metric] == out['all'][metric]
        for counts in out.values():
            assert counts['gains'] - counts['losses'] == counts['delta']
            assert counts['gains'] + counts['losses'] <= counts['changed']
        output[ds] = out
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--external', type=Path, help='Verify or extract annotation metadata')
    args = parser.parse_args()
    cases = cases_at(args.run, 'main')
    source = args.run/'group_sizes.csv'
    if args.external is not None:
        fresh = from_sources(args.run, args.external, cases)
        if not source.exists():
            summarize(cases, fresh)
            with source.open('x', encoding='utf8', newline='') as dst:
                w = csv.writer(dst)
                w.writerow(HEADER)
                for key, values in sorted(fresh.items()):
                    w.writerow((*key, *values))
        if fresh != read_groups(source):
            raise ValueError('Saved group sizes disagree with corpus annotations')
    result = summarize(cases, read_groups(source))
    (args.run/'group_scores.json').write_bytes((json.dumps(result, indent=2)+'\n').encode())
    for name, row in result['external'].items():
        print(name, row['n'], row['numbers'], row['arguments'], row['delta'])


if __name__ == '__main__':
    main()
