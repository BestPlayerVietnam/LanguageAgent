"""Post-hoc description of the 12-word instruction. Never change credit or prompts."""
import csv
import json
import sys
from pathlib import Path

FIELDS=['support','challenge','quote']


def collect(root,dest):
    plan=json.loads((root/'lock.json').read_bytes())['docs']
    with (dest/'word_counts.csv').open('w',encoding='utf8',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['dataset','doc','target']+FIELDS)
        for key,d in sorted(plan.items()):
            for t in sorted(d['main']):
                folder=root/'main'/key/str(t)
                ev=json.loads((folder/'review.json').read_bytes())
                raw=json.loads(ev['raw'])
                assert ev['finish']=='stop' and set(raw)==set(FIELDS+['answer'])
                w.writerow(key.split('/')+[t]+[len(raw[k].split()) for k in FIELDS])


def measure(dest):
    with (dest/'word_counts.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    with (dest/'main.csv').open(encoding='utf8') as f:
        expected={(x['dataset'],x['doc'],x['target']) for x in csv.DictReader(f) if x['role']=='review'}
    assert {(x['dataset'],x['doc'],x['target']) for x in rows}==expected and len(expected)==len(rows)
    result={}
    for ds in ['rucoco','gum','external','lab']:
        part=[x for x in rows if x['dataset']==ds or (ds=='external' and x['dataset']!='lab')]
        result[ds]=dict(n=len(part),over={k:sum(int(x[k])>12 for x in part) for k in FIELDS},
            any_over=sum(any(int(x[k])>12 for k in FIELDS) for x in part))
    (dest/'word_counts.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result['external'])


if __name__=='__main__':
    dest=Path(sys.argv[1])
    if len(sys.argv)>2:
        collect(Path(sys.argv[2]),dest)
    measure(dest)
