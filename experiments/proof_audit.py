"""Cross-check sample, responses and credit from original native annotations.

Use python -m experiments.proof_audit LAB RUN --prior runs. In a portable
archive add --csv-only and provide all three corpora. Never use -O here.
"""
import argparse
import csv
import hashlib
import json
import re
import string
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile


def load(path):
    return json.loads(path.read_bytes())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def native(raw):
    src=json.loads(raw.decode('utf-8-sig'))
    # Offsets are in UTF-16 units in these two corpora.
    matches=sorted((a,b,k) for k,spans in enumerate(src['entities']) for a,b in spans)
    return src['text'],matches,True


def gum_reverse(raw):
    """Parse from the end, pairing closing tags with earlier opening tags."""
    tokens=[]
    tags=[]
    offset=0
    for line in raw.decode('utf8').splitlines():
        if not line or line.startswith('#'):continue
        n,word,tag=line.split('\t')
        assert int(n)==len(tokens)
        tokens.append(word)
        if tag!='_':
            for chunk in re.split(r'(?=\()|(?<=\))',tag):
                if not chunk:continue
                group=int(chunk.strip('()').split('-',2)[1])
                tags.append((group,offset,offset+len(word),chunk.startswith('('),chunk.endswith(')')))
        offset+=len(word)+1
    ends=defaultdict(list)
    mentions=[]
    for group,left,right,start,stop in reversed(tags):
        assert start or stop
        if stop:ends[group].append(right)
        if start:mentions.append((left,ends[group].pop(),group))
    assert all(not v for v in ends.values())
    return ' '.join(tokens),sorted(mentions),False


def normalized(s):
    s=s.translate(str.maketrans('‘’“”',2*chr(39)+2*chr(34)))
    return ' '.join(''.join(c for c in s if c not in string.punctuation).lower().split())


def decoded(ev,t):
    if ev['finish']!='stop':
        return None,'finish'
    try:
        pairs=json.loads(ev['raw'],object_pairs_hook=lambda pairs:pairs)
        if not isinstance(pairs,list) or not ev['raw'].lstrip().startswith('{'):return None,'schema'
        obj=dict(pairs)
        fields={'answer','support','challenge','quote'} if ev['step']=='review' else {'answer'}
        if set(obj)!=fields or len(obj)!=len(pairs):return None,'schema'
        if any(type(obj[k])!=str or not obj[k].strip() for k in fields-{'answer'}):return None,'schema'
        if type(obj['answer'])!=int:return None,'schema'
        if not 0<=obj['answer']<t:return None,'range'
        return obj,''
    except (ValueError,TypeError):
        return None,'schema'


def prefix(text,marks,t,utf16):
    end=marks[t-1][1]
    if utf16:end=len(text.encode('utf-16-le')[:2*end].decode('utf-16-le'))
    return text[:end+320]


def verify(args,stage,ids):
    run=args.run
    lock=load(run/'lock.json')
    prior={}
    for name,sig in lock['prior'].items():
        path=args.prior/name/'lock.json'
        assert sha(path.read_bytes())==sig
        prior[name]=load(path)['docs']
    for name,sig in lock['sources'].items():
        assert sha(Path(__file__).with_name(name).read_bytes())==sig
    with (run/(stage+'.csv')).open(encoding='utf8') as f:
        table=list(csv.DictReader(f))
    cases=defaultdict(dict)
    for r in table:
        group=cases[(r['dataset']+'/'+r['doc'],int(r['target']))]
        assert r['role'] not in group
        group[r['role']]=r
    assert len(cases)==(1032 if stage=='main' else 9)
    checked=set()
    stats=Counter()
    byset=Counter()
    corpus_files=set()
    with ZipFile(args.external/'rucoco-v1.zip') as bundle:
        for key,info in lock['docs'].items():
            ds,name=key.split('/')
            if ds=='lab':
                b=(args.lab/(name+'.json')).read_bytes()
                text,marks,u=native(b)
                history=[prior['coref-read-v1'][name],prior['coref-feedback-v2'][key],prior['coref-gate-v3'][key]]
                blocked={i for h in history for i in h['pilot']+h['main']}
                assert all(h['sha256']==info['sha256'] for h in history)
            else:
                assert not any(key in d for d in prior.values())
                blocked=set()
                if ds=='gum':
                    assert name.startswith('GUM_') and not name.startswith('GUM_reddit_')
                    b=(args.external/'gum/coref/gum/conll'/(name+'.conll')).read_bytes()
                    text,marks,u=gum_reverse(b)
                else:
                    assert ds=='rucoco'
                    b=bundle.read(name+'.json')
                    text,marks,u=native(b)
            assert sha(b)==info['sha256']
            fp=sha(' '.join(text.split()).encode())
            assert fp not in corpus_files
            corpus_files.add(fp)
            indices=sorted(set(range(2,len(marks)+1))-blocked,key=lambda j:sha(f'proof|42|{key}|{j}'.encode()))
            assert info['main']==indices[1:(7 if ds=='lab' else 5)]
            assert info['pilot'] in ([],indices[:1])
            for t in info[stage]:
                checked.add((key,t))
                byset[ds]+=1
                rows=cases[key,t]
                arms={'direct','review','blind','numbers','arguments','quote','verified','vote'}
                assert set(rows)==arms
                accepted={i for i in range(1,t) if marks[i-1][2]==marks[t-1][2]} or {0}
                if not args.csv_only:
                    folder=run/stage/key/str(t)
                    events={p.stem:load(p) for p in folder.glob('*.json') if p.name!='result.json'}
                    parsed={}
                    for s,ev in events.items():
                        assert ev['step']==s and ev['generation'] and ev['generation'] not in ids
                        ids.add(ev['generation'])
                        assert ev['provider'].lower()=='deepinfra' and ev['model']=='qwen/qwen3.5-9b'
                        parsed[s],bad=decoded(ev,t)
                        if bad:stats[bad]+=1
                        stats['calls']+=1
                        stats['input_tokens']+=ev['prompt']
                        stats['output_tokens']+=ev['completion']
                    available=parsed['direct'] is not None and parsed['review'] is not None
                    assert set(events)==(arms-{'vote'} if available else {'direct','review','blind'})
                    if parsed['review'] is None:
                        check=''
                    else:
                        q=normalized(parsed['review']['quote'])
                        check=str(bool(q) and q in normalized(prefix(text,marks,t,u)))
                voter=[json.loads(rows[k]['answer']) for k in ('direct','review','blind')]
                for k,z in rows.items():
                    prediction=json.loads(z['answer'])
                    assert (prediction is None)==bool(z['error'])
                    assert int(z['new'])==int(accepted=={0})
                    if k=='vote':
                        assert prediction==(None if None in voter else voter)
                    if prediction is None:
                        credit=0
                    elif k=='vote':
                        p,q,s=prediction
                        if p==q or p==s:credit=int(p in accepted)
                        elif q==s:credit=int(q in accepted)
                        else:credit=sum(i in accepted for i in voter)/3
                    else:
                        assert type(prediction)==int and 0<=prediction<t
                        credit=int(prediction in accepted)
                    assert abs(float(z['correct'])-credit)<1e-10
                    if not args.csv_only:
                        assert z['found']==check
                        if k in ('direct','review','blind'):
                            steps=[k]
                        else:
                            steps=['direct','review']
                            if k=='vote':steps.append('blind')
                            elif available:steps.append(k)
                        if k!='vote':
                            expected=parsed.get(k)
                            assert prediction==(None if expected is None else expected['answer'])
                        assert int(z['tokens'])==sum(events[s]['prompt']+events[s]['completion'] for s in steps)
    assert checked==set(cases)
    assert dict(byset)==({'lab':72,'rucoco':480,'gum':480} if stage=='main' else dict(lab=3,rucoco=3,gum=3))
    return dict(cases=dict(byset),rows=len(table),events=dict(stats))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('lab',type=Path)
    cli.add_argument('run',type=Path)
    cli.add_argument('--prior',type=Path,default=Path('runs'))
    cli.add_argument('--external',type=Path,default=Path('data/external'))
    cli.add_argument('--csv-only',action='store_true')
    cli.add_argument('--pilot-only',action='store_true')
    args=cli.parse_args()
    ids=set()
    for stage in (['pilot'] if args.pilot_only else ['pilot','main']):
        result=verify(args,stage,ids)
        if not args.csv_only:
            (args.run/(stage+'-audit.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
        print(stage,result)
