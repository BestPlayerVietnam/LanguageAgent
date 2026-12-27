"""Launcher for the fixed-text interactive review study."""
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
from .coref_multi import prepare, sha
from .coref_feedback import trial
from .coref import canonical


def lock(opts):
    prev=opts.previous.read_bytes()
    if sha(prev)!='13b1beb09d00efa0ebdc69ddb26d6581bddf9284e3cddebba93fe33024201f42':
        raise ValueError("Unknown prior sample")
    docs,plan=prepare(opts.lab,opts.external,json.loads(prev)['docs'])
    code=("coref.py","coref_run.py","coref_multi.py","coref_feedback.py","feedback_run.py",
          "feedback_plan.md","feedback_score.py")
    sources={s:sha((ROOT/"experiments"/s).read_bytes()) for s in code}
    settings=dict(docs=plan,sources=sources,upstream=UPSTREAM,previous=sha(prev),python=sys.version)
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
        order=['interactive','parallel']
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
