"""Launcher for the selective adjudication study."""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path
import requests

from languageagent.engine import UPSTREAM, load_loop
from .coref_run import get_event, route, write_new, ROOT, STOP
from collections import defaultdict
from .coref_multi import inputs, sha
from .coref_feedback import decode, request
from .coref import digest
from .coref import canonical


def trial(view,call):
    text=view.given(full=True)
    n=len(view.previous)
    draft,err=decode(call('direct',request(text,'direct')),'direct',n)
    review,issue=decode(call('independent',request(text,'review')),'review',n)
    def record(obj,error,steps):
        return dict(answer=None if error else obj['answer'],error=error or "",steps=steps)
    rows={"direct":record(draft,err,['direct']),
          "independent":record(review,issue,['independent'])}
    steps=['direct','independent']
    if err or issue:
        rows['parallel']=record(None,'draft_'+err if err else 'review_'+issue,steps)
    else:
        body=request(text,'revise',draft=draft['answer'],feedback=review)
        y,failure=decode(call('parallel',body),'revise',n)
        rows['parallel']=record(y,failure,steps+['parallel'])
    return dict(rows=rows,source=digest(text.encode()))


def lock(opts):
    original=(opts.gate/'lock.json').read_bytes()
    if sha(original)!='8fd3b65fc0d4c28c6ad93c76207b179102954dfe77d7c4754df0467595ff300d':
        raise ValueError("Different sample")
    plan=json.loads(original)['docs']
    docs={}
    for ds,name,sig,(doc,_) in inputs(opts.lab,opts.external):
        key=ds+'/'+name
        if key in plan:
            if sig!=plan[key]['sha256']:
                raise ValueError("Corpus mismatch")
            docs[key]=doc
    assert set(docs)==set(plan)
    code=("coref.py","coref_run.py","coref_multi.py","coref_feedback.py","routing_run.py",
          "routing_confirm.md","routing_score.py","feedback_routing.py","routing_intervals.py")
    sources={s:sha((ROOT/"experiments"/s).read_bytes()) for s in code}
    settings=dict(docs=plan,sources=sources,upstream=UPSTREAM,gate=sha(original),python=sys.version)
    opts.run.mkdir(exist_ok=True,parents=True)
    write_new(opts.run/"lock.json",settings)
    print("Lock",sha(canonical(settings)),flush=True)
    return docs,plan


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=["freeze","pilot","main","replay"])
    cli.add_argument("lab",type=Path)
    cli.add_argument("run",type=Path)
    cli.add_argument("--external",type=Path,default=ROOT/"data/external")
    cli.add_argument("--gate",type=Path,default=ROOT/"runs/coref-gate-v3")
    cli.add_argument("--paid",action="store_true")
    cli.add_argument("--workers",type=int,default=8)
    opts=cli.parse_args()
    docs,plan=lock(opts)
    replay=opts.mode=='replay'
    if opts.mode=='freeze':
        return
    if not replay:
        if not opts.paid or not os.environ.get("ROUTERAI_API_KEY"):
            cli.error("Requires explicit live flag and key")
        loop=load_loop(ROOT/'modules/ouroboros')
        write_new(opts.run/'route.json',route())
    else:
        loop=None
    jobs=[]
    for key,info in plan.items():
        for stage in ('pilot','main'):
            for t in info[stage]:
                f=opts.run/stage/key/str(t)
                if stage=='pilot' and opts.mode=='main' and not (f/'result.json').exists():
                    cli.error("Missing pilot")
                if replay or opts.mode==stage:
                    jobs.append((key,t,f))
    jobs.sort(key=lambda x:sha(f"job/{x[0]}/{x[1]}".encode()))

    def task(job):
        key,t,f=job
        f.mkdir(parents=True,exist_ok=True)
        with requests.Session() as session:
            def call(step,body):
                if step=='direct':
                    prior=opts.gate/f.relative_to(opts.run)/'direct.json'
                    draft=json.loads(prior.read_bytes())
                    assert draft['step']==step and draft['request']==digest(canonical(body))
                    write_new(f/'direct.json',draft)
                if replay and not (f/(step+'.json')).is_file():
                    raise FileNotFoundError("Incomplete journal")
                return get_event(f,step,body,loop,session)
            result=trial(docs[key].view(t),call)
            write_new(f/'result.json',result)
    start=time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=opts.workers) as executor:
        tasks=[executor.submit(task,job) for job in jobs]
        try:
            for i,done in enumerate(cf.as_completed(tasks),1):
                done.result()
                if i%60==0 or i==len(jobs):
                    print(i,len(tasks),round(time.monotonic()-start,1),flush=True)
        except BaseException:
            STOP.set()
            for t in tasks:t.cancel()
            raise


if __name__=="__main__":
    main()
