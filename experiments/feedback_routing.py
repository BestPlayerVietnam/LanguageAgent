"""Supplementary replay, see feedback_routing.md. The action ignores labels."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys


def action(proposal,review):
    if proposal is None or review is None:
        return "fail"
    return "accept" if proposal==review else "adjudicate"


def address(r):
    return None if r['error'] else int(r['answer'])


def replay(table):
    rows=defaultdict(dict)
    with table.open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            rows[r['dataset'],r['doc'],r['target']][r['arm']]=r
    output={}
    for dataset in ('lab','rucoco','litbank'):
        a=[r for (ds,_,_),r in rows.items() if ds==dataset]
        assert len(a)==240
        valid=trigger=initial=always=correct=gains=losses=0
        for r in a:
            decision=action(address(r['direct']),address(r['independent']))
            if decision=='fail':
                continue
            valid+=1
            trigger+=int(decision=='adjudicate')
            x=int(r['direct']['correct'])
            y=int(r['parallel']['correct'])
            initial+=x
            always+=y
            correct+=x if decision=='accept' else y
            gains+=int(decision=='adjudicate' and y>x)
            losses+=int(decision=='adjudicate' and y<x)
        assert valid and correct==initial+gains-losses
        random=initial+(always-initial)*trigger/valid
        output[dataset]=dict(n=len(a),valid=valid,arbitrate=trigger,stopped=valid-trigger,
                             original=initial,always=always,conditional=correct,random_expected=random,
                             versus_random_pp=(correct-random)*100/len(a),gains=gains,losses=losses)
    return output


if __name__=='__main__':
    root=Path(sys.argv[1])
    result=replay(root/'main.csv')
    (root/'routing.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result)
