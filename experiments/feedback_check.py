"""Audit a feedback trial independently of loader, controller, and scorer.

Example: python experiments/feedback_check.py PATH_TO_LAB runs/coref-feedback-v2
Add --csv-only to use the distributable material without provider replies.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile


def read_file(path):
    return json.loads(path.read_bytes())


def hash_bytes(b):
    return hashlib.sha256(b).hexdigest()


def source_rows(lab, ext, name, dataset, sha):
    if dataset=="litbank":
        b=(ext/"litbank"/"coref"/"conll"/(name+".conll")).read_bytes()
        assert hash_bytes(b)==sha
        ordered=[]
        active=defaultdict(list)
        # Independently walk from the right, using end positions as stack entries.
        lines=[l for l in b.decode().splitlines() if l and not l.startswith('#')]
        for i in range(len(lines)-1,-1,-1):
            label=lines[i].split('\t')[-1]
            for cell in reversed(label.split('|')):
                if cell in ('','_','-'):
                    continue
                k=int(re.search(r'\d+',cell).group())
                if cell.endswith(')'):
                    active[k].append(i)
                if cell.startswith('('):
                    ordered.append((i,active[k].pop(),k))
        assert all(not ends for ends in active.values())
        return sorted(ordered)
    if dataset=="rucoco":
        with ZipFile(ext/'rucoco-v1.zip') as store:
            b=store.read(name+".json")
    else:
        assert dataset=='lab'
        b=(lab/(name+".json")).read_bytes()
    assert hash_bytes(b)==sha
    # Unit conversion is monotone. Order in exported UTF-16 coordinates suffices.
    data=json.loads(b.decode("utf-8-sig"))
    return sorted((l,r,g) for g,spans in enumerate(data['entities']) for l,r in spans)


def verify(opts,stage):
    folder=opts.run
    lock=read_file(folder/'lock.json')
    old=read_file(opts.previous)
    assert hash_bytes(opts.previous.read_bytes())==lock['previous']
    for f,h in lock["sources"].items():
        assert hash_bytes(Path(__file__).with_name(f).read_bytes())==h
    with (folder/(stage+".csv")).open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    idx={(r['dataset'],r['doc'],int(r['target']),r['arm']):r for r in rows}
    assert len(rows)==len(idx)==(2880 if stage=="main" else 24)
    counts=Counter()
    actual=Counter()
    taken=set()
    generations=set()
    for key,info in lock["docs"].items():
        ds,name=key.split('/')
        mentions=source_rows(opts.lab,opts.external,name,ds,info["sha256"])
        eligible=set(range(2,len(mentions)+1))
        if ds=='lab':
            p=old['docs'][name]
            assert p['sha256']==info['sha256']
            eligible-=set(p['main']+p['pilot'])
        ordered=sorted(eligible,key=lambda t:hash_bytes(f"feedback-42|{key}|{t}".encode()))
        assert info['main']==ordered[1:(21 if ds=='lab' else 5)]
        assert info['pilot'] in ([],ordered[:1])
        for t in info[stage]:
            expected={i for i,(_,_,c) in enumerate(mentions[:t-1],1) if c==mentions[t-1][-1]}
            if not opts.csv_only:
                logs={f.stem:read_file(f) for f in (folder/stage/key/str(t)).glob('*.json') if f.stem!='result'}
                actual["calls"]+=len(logs)
                for step,ev in logs.items():
                    assert ev['generation'] not in generations and ev["step"]==step
                    generations.add(ev["generation"])
                    assert ev['model']=='qwen/qwen3.5-9b' and ev['provider'].lower()=='deepinfra'
                    actual["prompt"]+=ev["prompt"]
                    actual["completion"]+=ev["completion"]
                def parse(step):
                    ev=logs[step]
                    if ev['finish']!='stop':return None
                    try:
                        obj=json.loads(ev['raw'])
                    except (ValueError,TypeError):
                        return None
                    fields={'answer'}
                    if step.endswith('review'):
                        fields.update({'support','challenge'})
                    if type(obj)!=dict or set(obj)!=fields:
                        return None
                    if any(not isinstance(obj[k],str) or not obj[k].strip() for k in fields-{'answer'}):
                        return None
                    return obj if type(obj['answer'])==int and 0<=obj['answer']<t else None
                paths={'direct':['draft'],'independent':['parallel_review']}
                draft=parse('draft')
                for arm,other in [('parallel','interactive'),('interactive','parallel')]:
                    steps=['draft']
                    if draft or arm=='parallel':
                        steps.append(arm+'_review')
                    if draft and parse(arm+'_review'):
                        actual_step=arm+'_revise'
                        if actual_step not in logs:
                            assert parse(arm+'_review')==parse(other+'_review')
                            actual_step=other+'_revise'
                        steps.append(actual_step)
                    paths[arm]=steps
                assert set(sum(paths.values(),[]))==set(logs)
            for arm in ('direct','independent','interactive','parallel'):
                rowkey=(ds,name,t,arm)
                taken.add(rowkey)
                z=idx[rowkey]
                pred=None if not z['answer'] else int(z['answer'])
                assert (pred is None)==bool(z['error'])
                assert pred is None or 0<=pred<t
                assert int(z['new'])==int(not expected)
                assert int(z['correct'])==int((pred in expected) if expected else pred==0)
                if not opts.csv_only:
                    answers=[parse(k) for k in paths[arm]]
                    assert pred==(answers[-1]['answer'] if all(answers) else None)
                    assert int(z['tokens'])==sum(logs[k]['prompt']+logs[k]['completion'] for k in paths[arm])
                counts[ds]+=1
    assert set(idx)==taken and len(set(counts.values()))==1
    output=dict(checked=dict(counts),actual=dict(actual))
    if not opts.csv_only:
        (folder/(stage+'-audit.json')).write_text(json.dumps(output,indent=2),encoding='utf8')
    print(stage,output)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('lab',type=Path)
    cli.add_argument('run',type=Path)
    cli.add_argument('--external',type=Path,default=Path("data/external"))
    cli.add_argument('--previous',type=Path,default=Path("runs/coref-read-v1/lock.json"))
    cli.add_argument('--csv-only',action='store_true')
    cli.add_argument('--pilot-only',action='store_true')
    options=cli.parse_args()
    verify(options,'pilot')
    if not options.pilot_only:
        verify(options,'main')
