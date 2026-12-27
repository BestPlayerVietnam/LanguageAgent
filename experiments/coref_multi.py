"""Fixed-context coreference trials. Do not import a model client in this module."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from .coref import Document, split_document

DESIGN = {"lab":(12,20), "rucoco":(60,4), "litbank":(60,4)}
PACKAGE_SHA="6fbbf303b0730023811a59e7d1a3155f416a4138e714caaea180d6dfa588864a"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def litbank(raw):
    """LitBank CoNLL final tab field, tokenized text rejoined with spaces."""
    words, left, right, groups = [], [], [], defaultdict(list)
    opened = defaultdict(list)
    offset=0
    for row in raw.decode('utf8').splitlines():
        if not row or row.startswith('#'):
            continue
        tok = row.split('\t')
        assert len(tok)==13 and tok[3]
        j=len(words)
        words.append(tok[3])
        left.append(offset)
        right.append(offset+len(tok[3]))
        offset=right[-1]+1
        for part in tok[-1].split('|'):
            if part in ('','-','_'):
                continue
            group=int(part.strip('()'))
            if part.startswith('('):
                opened[group].append(j)
            if part.endswith(')'):
                groups[group].append((left[opened[group].pop()],right[j]))
    assert not any(opened.values())
    spans=sorted((a,b,k) for k,v in groups.items() for a,b in v)
    intervals=tuple((a,b) for a,b,_ in spans)
    assert len(intervals)==len(set(intervals)) and len(intervals)>1
    return Document(' '.join(words),intervals),tuple(k for a,b,k in spans)


def inputs(lab, external):
    for f in sorted(lab.glob('*.json')):
        raw=f.read_bytes()
        yield 'lab',f.stem,sha(raw),split_document(json.loads(raw.decode("utf-8-sig")))
    bundle=external/'rucoco-v1.zip'
    if sha(bundle.read_bytes())!=PACKAGE_SHA:
        raise ValueError('Unexpected RuCoCo release')
    with ZipFile(bundle) as z:
        for name in sorted(z.namelist()):
            if name.endswith('.json'):
                raw=z.read(name)
                yield 'rucoco',Path(name).stem,sha(raw),split_document(json.loads(raw.decode('utf-8-sig')))
    for f in sorted((external/'litbank/coref/conll').glob('*.conll')):
        raw=f.read_bytes()
        yield 'litbank',f.stem,sha(raw),litbank(raw)


def shuffled(xs,key):
    return sorted(xs,key=lambda x:sha(f"feedback-42|{key}|{x}".encode()))


def prepare(lab,external,previous):
    docs,plans,used={},defaultdict(dict),set()
    for ds,name,sig,(doc,_) in inputs(lab,external):
        if ds=='lab':
            if previous[name]['sha256']!=sig:
                raise ValueError("Mismatched lab edition")
            exclude=set(previous[name]['main']+previous[name]['pilot'])
        else:
            exclude=set()
        n=DESIGN[ds][1]
        choices=set(range(2,len(doc.spans)+1))-exclude
        if len(choices)<n+1:
            continue
        key=ds+'/'+name
        idx=shuffled(choices,key)
        plans[ds][name]=dict(sha256=sig,pilot=idx[:1],main=idx[1:n+1])
        docs[key]=doc
    plan={}
    for ds,(count,_) in DESIGN.items():
        names=shuffled(plans[ds],ds)
        assert len(names)>=count
        for j,name in enumerate(names[:count]):
            key=ds+'/'+name
            doc=docs[key]
            h=sha(' '.join(doc.text.split()).encode())
            if h in used:
                raise ValueError("Duplicate document")
            used.add(h)
            info=plans[ds][name]
            if j>=2:
                info['pilot']=[]
            for t in info['main']+info['pilot']:
                assert all(b<=len(doc.view(t).text) for a,b in doc.spans[:t-1])
            plan[key]=info
    return {k:docs[k] for k in plan},plan
