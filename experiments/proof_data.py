"""New documents for the citation experiment. No model transport or inference."""
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
from .coref import Document, split_document
from .coref_multi import PACKAGE_SHA, sha

GUM_COMMIT="1d999e5a0327ecb83015007774f6a9be23ecbc41"
DESIGN={"rucoco":(120,4),"gum":(120,4),"lab":(12,6)}
PREVIOUS={
    "coref-read-v1":"13b1beb09d00efa0ebdc69ddb26d6581bddf9284e3cddebba93fe33024201f42",
    "coref-feedback-v2":"ad6b028c95f001112d5fbf01dac08630162842f299b0a14b0e014ade80e26dbd",
    "coref-gate-v3":"8fd3b65fc0d4c28c6ad93c76207b179102954dfe77d7c4754df0467595ff300d"
}


def gum_doc(raw):
    """GUM native CoNLL. Strip entity types and Wikification, keep the group ID."""
    opened=defaultdict(list)
    words,mentions=[],[]
    start=0
    for line in raw.decode('utf8').splitlines():
        if not line or line.startswith('#'):
            continue
        number,word,labels=line.split('\t')
        assert int(number)==len(words) and word
        words.append(word)
        end=start+len(word)
        if labels!='_':
            j=0
            for m in re.finditer(r'(\()?([a-z]+)-(\d+)(?:-[^()]+)?(\))?',labels):
                if m.start()!=j or not (m[1] or m[4]):
                    raise ValueError("Broken GUM annotation")
                k=int(m[3])
                if m[1]:
                    opened[k].append(start)
                if m[4]:
                    mentions.append((opened[k].pop(),end,k))
                j=m.end()
            assert j==len(labels)
        start=end+1
    assert not any(opened.values())
    mentions.sort()
    spans=tuple((a,b) for a,b,k in mentions)
    assert len(set(spans))==len(spans)
    return Document(" ".join(words),spans),tuple(k for a,b,k in mentions)


def corpus(lab,ext):
    bundle=ext/'rucoco-v1.zip'
    if sha(bundle.read_bytes())!=PACKAGE_SHA:
        raise ValueError('Wrong RuCoCo archive')
    with ZipFile(bundle) as z:
        for f in sorted(z.namelist()):
            if f.endswith('.json'):
                raw=z.read(f)
                yield 'rucoco',Path(f).stem,sha(raw),split_document(json.loads(raw.decode('utf-8-sig')))
    for f in sorted((ext/'gum/coref/gum/conll').glob('GUM_*.conll')):
        if not f.name.startswith('GUM_reddit_'):
            raw=f.read_bytes()
            yield 'gum',f.stem,sha(raw),gum_doc(raw)
    for f in sorted(lab.glob('*.json')):
        raw=f.read_bytes()
        yield 'lab',f.stem,sha(raw),split_document(json.loads(raw.decode('utf-8-sig')))


def order(xs,k):
    return sorted(xs,key=lambda x:sha(f'proof|42|{k}|{x}'.encode()))


def prepare(lab,ext,prior):
    previous=[]
    for name,h in PREVIOUS.items():
        b=(prior/name/'lock.json').read_bytes()
        if sha(b)!=h:
            raise ValueError('Wrong prior manifest')
        previous.append(json.loads(b)['docs'])
    pool=defaultdict(dict)
    unavailable=set()
    for ds,name,sig,(doc,_) in corpus(lab,ext):
        key=ds+'/'+name
        h=sha(" ".join(doc.text.split()).encode())
        skip=set()
        if ds=='lab':
            for p in (previous[0][name],previous[1][key],previous[2][key]):
                assert sig==p['sha256']
                skip.update(p['main']+p['pilot'])
        elif any(key in p for p in previous[1:]):
            unavailable.add(h)
            continue
        choices=set(range(2,len(doc.spans)+1))-skip
        if len(choices)>=DESIGN[ds][1]+1:
            pool[ds][name]=(sig,h,doc,choices)
    docs,plan={},{}
    for ds,(n,m) in DESIGN.items():
        names=order(pool[ds],ds)
        assert len(names)>=n
        for i,name in enumerate(names[:n]):
            sig,h,doc,choices=pool[ds][name]
            if h in unavailable:
                raise ValueError("Duplicate document")
            unavailable.add(h)
            key=ds+'/'+name
            draw=order(choices,key)
            docs[key]=doc
            plan[key]=dict(sha256=sig,pilot=draw[:1] if i<3 else [],main=draw[1:m+1])
            for t in plan[key]['main']+plan[key]['pilot']:
                assert max(b for _,b in doc.spans[:t-1])<=len(doc.view(t).text)
    return docs,plan
