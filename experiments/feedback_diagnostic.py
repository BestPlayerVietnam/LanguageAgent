"""Exploratory mediation diagnostics. Never used to make predictions."""
import csv,json,sys
from collections import Counter,defaultdict
from pathlib import Path

run=Path(sys.argv[1])
rows=defaultdict(dict)
with (run/'main.csv').open(encoding='utf8') as f:
    for r in csv.DictReader(f):
        rows[r['dataset'],r['doc'],r['target']][r['arm']]=r
out=[]
for (ds,doc,target),r in rows.items():
    if any(z['error'] for z in r.values()):
        continue
    folder=run/'main'/ds/doc/target
    def answer(name):
        return str(json.loads(json.loads((folder/(name+'.json')).read_bytes())['raw'])['answer'])
    assert answer("draft")==r['direct']['answer']
    assert answer('parallel_review')==r['independent']['answer']
    out.append(dict(dataset=ds,doc=doc,target=target,review_interactive=answer('interactive_review'),
                    review_parallel=answer('parallel_review'),draft=answer('draft'),
                    correct_draft=r['direct']['correct'],
                    correct_parallel=r['parallel']['correct'],
                    correct_interactive=r['interactive']['correct']))
with (run/'diagnostic.csv').open("w",encoding="utf8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
