"""Cross-check the separate decision experiment from provider journals or CSV."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from experiments.feedback_check import read_file, hash_bytes, source_rows


def verify(opts,stage):
    folder=opts.run
    lock=read_file(folder/'lock.json')
    old=read_file(opts.previous)
    recent=read_file(opts.recent)['docs']
    assert hash_bytes(opts.recent.read_bytes())==lock['recent']
    assert hash_bytes(opts.previous.read_bytes())==lock['previous']
    for f,h in lock["sources"].items():
        assert hash_bytes(Path(__file__).with_name(f).read_bytes())==h
    with (folder/(stage+".csv")).open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    idx={(r['dataset'],r['doc'],int(r['target']),r['arm']):r for r in rows}
    assert len(rows)==len(idx)==(2160 if stage=="main" else 18)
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
            q=recent[key]
            assert q['sha256']==info['sha256']
            eligible-=set(q['main']+q['pilot'])
        else:
            assert key not in recent
        ordered=sorted(eligible,key=lambda t:hash_bytes(f"gate-42|{key}|{t}".encode()))
        assert info['main']==ordered[1:(21 if ds=='lab' else 7 if ds=='litbank' else 5)]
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
                    if step in ('linked','blind'):
                        if type(obj)==dict and set(obj)=={'linked'} and type(obj['linked'])==bool:
                            return obj['linked']
                    elif type(obj)==dict and set(obj)=={'answer'} and type(obj['answer'])==int:
                        if int(step=='rank')<=obj['answer']<t:
                            return obj['answer']
                    return None
                address=parse('rank')
                paths={'direct':['direct']}
                for role in ('blind','linked'):
                    paths[role]=['rank']+([] if address is None else [role])
                assert set(sum(paths.values(),[]))==set(logs)
            for arm in ('direct','blind','linked'):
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
                    if arm=='direct':
                        assert pred==answers[0]
                    elif None in answers:
                        assert pred is None
                    else:
                        assert pred==answers[0]*int(answers[1])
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
    cli.add_argument('--recent',type=Path,default=Path("runs/coref-feedback-v2/lock.json"))
    cli.add_argument('--csv-only',action='store_true')
    cli.add_argument('--pilot-only',action='store_true')
    options=cli.parse_args()
    verify(options,'pilot')
    if not options.pilot_only:
        verify(options,'main')
