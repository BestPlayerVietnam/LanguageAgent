"""Cross-check the selective routing experiment from provider journals or CSV."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from experiments.feedback_check import read_file, hash_bytes, source_rows


def verify(opts,stage):
    folder=opts.run
    lock=read_file(folder/'lock.json')
    assert lock['gate']==hash_bytes((opts.gate/'lock.json').read_bytes())
    assert lock['docs']==read_file(opts.gate/'lock.json')['docs']
    with (opts.gate/(stage+'.csv')).open(encoding='utf8') as f:
        drafts={(r['dataset'],r['doc'],int(r['target'])):r for r in csv.DictReader(f) if r['arm']=='direct'}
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
                    keys={'answer','support','challenge'} if step=='independent' else {'answer'}
                    if type(obj)!=dict or set(obj)!=keys:
                        return None
                    if any(type(obj[k])!=str or not obj[k].strip() for k in keys-{'answer'}):
                        return None
                    return obj['answer'] if type(obj['answer'])==int and 0<=obj['answer']<t else None
                assert logs['direct']==read_file(opts.gate/stage/key/str(t)/'direct.json')
                paths={'direct':['direct'],'independent':['independent'],'parallel':['direct','independent']}
                if all(parse(k) is not None for k in paths['parallel']):
                    paths['parallel'].append('parallel')
                assert set(sum(paths.values(),[]))==set(logs)
            for arm in ('direct','independent','parallel'):
                rowkey=(ds,name,t,arm)
                taken.add(rowkey)
                z=idx[rowkey]
                if arm=='direct':assert drafts[ds,name,t]==z
                pred=None if not z['answer'] else int(z['answer'])
                assert (pred is None)==bool(z['error'])
                assert pred is None or 0<=pred<t
                assert int(z['new'])==int(not expected)
                assert int(z['correct'])==int((pred in expected) if expected else pred==0)
                if not opts.csv_only:
                    answers=[parse(k) for k in paths[arm]]
                    assert pred==(None if None in answers else answers[-1])
                    assert int(z['tokens'])==sum(logs[k]['prompt']+logs[k]['completion'] for k in paths[arm])
                counts[ds]+=1
    assert set(idx)==taken and len(set(counts.values()))==1
    output=dict(checked=dict(counts),actual=dict(actual),reused_drafts=len(drafts))
    if not opts.csv_only:
        (folder/(stage+'-audit.json')).write_text(json.dumps(output,indent=2),encoding='utf8')
    print(stage,output)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('lab',type=Path)
    cli.add_argument('run',type=Path)
    cli.add_argument('--external',type=Path,default=Path("data/external"))
    cli.add_argument('--gate',type=Path,default=Path("runs/coref-gate-v3"))
    cli.add_argument('--csv-only',action='store_true')
    cli.add_argument('--pilot-only',action='store_true')
    options=cli.parse_args()
    verify(options,'pilot')
    if not options.pilot_only:
        verify(options,'main')
