"""Independent verification of primary logs; standard library only. Run from repo root."""
from collections import Counter
from pathlib import Path
import csv, json, hashlib, sys

src, run = map(Path, sys.argv[1:3])
lock = json.loads((run/"lock.json").read_bytes())
for rel, expected in lock["sources"].items():
    assert hashlib.sha256(Path(rel).read_bytes()).hexdigest()==expected, rel
for stage in ("pilot","main"):
    with (run/(stage+".csv")).open(encoding="utf-8",newline="") as file:
        rows=list(csv.DictReader(file))
    expected = 12 if stage=="pilot" else 384
    index={(r['doc'],int(r['target']),r['arm']):r for r in rows}
    assert len(index)==len(rows)==5*expected
    seen=set()
    actual=Counter()
    errors=Counter()
    logical=Counter()
    for doc,info in lock['docs'].items():
        path=src/(doc+".json")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256']
        source=json.loads(path.read_text(encoding="utf-8-sig"))
        buf=source['text'].encode('utf-16-le')
        spans=sorted((tuple(a),c) for c,cluster in enumerate(source["entities"]) for a in cluster)
        decoded=[(len(buf[:2*a].decode("utf-16-le")),len(buf[:2*b].decode("utf-16-le"))) for (a,b),_ in spans]
        form=[" ".join(buf[2*a:2*b].decode("utf-16-le").casefold().split()) for (a,b),_ in spans]
        assert set(info["pilot"]).isdisjoint(info["main"])
        for t in info[stage]:
            folder=run/stage/doc/str(t)
            gold={j+1 for j,(_,cluster) in enumerate(spans[:t-1]) if cluster==spans[t-1][1]}
            same=[c==spans[t-1][1] for j,(_,c) in enumerate(spans[:t-1]) if form[j]==form[t-1]]
            cls='absent' if not same else 'same' if all(same) else 'mixed' if any(same) else 'other'
            calls={}
            for q in folder.glob('*.json'):
                if q.stem=='result':continue
                event=json.loads(q.read_bytes())
                assert event['step']==q.stem and event['provider'].lower()=='deepinfra'
                assert event['model']=='qwen/qwen3.5-9b'
                assert event['generation'] and event['generation'] not in seen
                seen.add(event['generation'])
                actual.update(requests=1,input=event["prompt"],output=event["completion"])
                calls[q.stem]=event
            def check(step,arm,field):
                x=calls[step]
                used.add(step)
                logical[arm+"_in"]+=x["prompt"]
                logical[arm+"_out"]+=x["completion"]
                logical[arm+"_n"]+=1
                if x['finish']!='stop':return None
                try: response=json.loads(x['raw'])
                except (ValueError,TypeError):return None
                fields={field}
                if step in ('delayed_select','adaptive_select'):
                    fields.update(('evidence','gaps'))
                if not isinstance(response,dict) or set(response)!=fields:return None
                if not all(isinstance(response[k],str) and response[k].strip() for k in fields-{field}):return None
                v=response[field]
                if type(v)==int and (field=='answer' or v>0) and 0<=v<t:return v
            def covers(i):
                if not i:return 0
                l,r=decoded[i-1]
                return int(any(l-320<=decoded[g-1][0] and decoded[g-1][1]<=r+320 for g in gold))
            used=set()
            memo={}
            for arm in ("direct","index","delayed","adaptive","plain"):
                z=index[doc,t,arm]
                first=second=ans=None
                if arm in ('direct','index'):
                    ans=check(arm,arm,'answer')
                else:
                    first=check('first',arm,'retrieval_query')
                    if first:
                        second=check(arm+'_select',arm,'retrieval_query')
                        if second:
                            step=memo.setdefault(second,arm+'_final')
                            ans=check(step,arm,'answer')
                assert [z[k] for k in ('first','second','answer')]==[str(i) if i is not None else '' for i in (first,second,ans)]
                assert bool(z['error'])==(ans is None)
                if ans is None:errors[arm+' '+z['error']]+=1
                assert int(z['correct'])==int(ans in gold if gold else ans==0)
                assert int(z['new'])==int(not gold) and z['form']==cls
                assert (int(z['hit1']),int(z['hit2']))==(covers(first),covers(second))
            assert used==set(calls)
    result=dict(checked=len(rows),distinct=len(seen),physical=dict(actual),logical=dict(logical),errors=dict(errors))
    print(stage,result)
    (run/(stage+'-audit.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
