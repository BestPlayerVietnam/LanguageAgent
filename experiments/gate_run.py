"""Launcher for the conditional antecedent study."""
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
from .coref_gate import trial, DESIGN
from .coref import canonical


def shuffled(xs,key):
    return sorted(xs,key=lambda x:sha(f"gate-42|{key}|{x}".encode()))


def prepare(lab,external,previous,recent):
    docs,plans,used={},defaultdict(dict),set()
    held=set()
    for ds,name,sig,(doc,_) in inputs(lab,external):
        if ds+'/'+name in recent:
            assert recent[ds+'/'+name]['sha256']==sig
            if ds!='lab':
                held.add(sha(' '.join(doc.text.split()).encode()))
                continue
        if ds=='lab':
            if previous[name]['sha256']!=sig:
                raise ValueError("Mismatched lab edition")
            exclude=set(previous[name]['main']+previous[name]['pilot'])
            prior=recent['lab/'+name]
            exclude.update(prior['pilot']+prior['main'])
        else:
            exclude=set()
        n=DESIGN[ds][1]
        choices=set(range(2,len(doc.spans)+1))-exclude
        if len(choices)<n+1:
            continue
        key=ds+'/'+name
        idx=shuffled(choices,key)
        plans[ds][name]=dict(sha256=sig,pilot=idx[:1],main=idx[1:n+1])
        docs[key]=doc
    plan={}
    for ds,(count,_) in DESIGN.items():
        names=shuffled(plans[ds],ds)
        assert len(names)>=count
        for j,name in enumerate(names[:count]):
            key=ds+'/'+name
            doc=docs[key]
            h=sha(' '.join(doc.text.split()).encode())
            if h in used or h in held:
                raise ValueError("Duplicate document")
            used.add(h)
            info=plans[ds][name]
            if j>=2:
                info['pilot']=[]
            for t in info['main']+info['pilot']:
                assert all(b<=len(doc.view(t).text) for a,b in doc.spans[:t-1])
            plan[key]=info
    return {k:docs[k] for k in plan},plan


def lock(opts):
    prev=opts.previous.read_bytes()
    if sha(prev)!='13b1beb09d00efa0ebdc69ddb26d6581bddf9284e3cddebba93fe33024201f42':
        raise ValueError("Unknown prior sample")
    recent=opts.recent.read_bytes()
    if sha(recent)!='ad6b028c95f001112d5fbf01dac08630162842f299b0a14b0e014ade80e26dbd':
        raise ValueError("Unknown feedback sample")
    docs,plan=prepare(opts.lab,opts.external,json.loads(prev)['docs'],json.loads(recent)['docs'])
    code=("coref.py","coref_run.py","coref_multi.py","coref_feedback.py","gate_run.py","coref_gate.py",
          "feedback_plan.md","gate_plan.md","gate_score.py")
    sources={s:sha((ROOT/"experiments"/s).read_bytes()) for s in code}
    settings=dict(docs=plan,sources=sources,upstream=UPSTREAM,previous=sha(prev),recent=sha(recent),python=sys.version)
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
    cli.add_argument("--previous",type=Path,default=ROOT/"runs/coref-read-v1/lock.json")
    cli.add_argument("--recent",type=Path,default=ROOT/"runs/coref-feedback-v2/lock.json")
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
        order=['linked','blind']
        if int(sha(f"order/{key}/{t}".encode()),16)%2:
            order.reverse()
        with requests.Session() as session:
            def call(step,body):
                if replay and not (f/(step+'.json')).is_file():
                    raise FileNotFoundError("Incomplete journal")
                return get_event(f,step,body,loop,session)
            result=trial(docs[key].view(t),call,order)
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
