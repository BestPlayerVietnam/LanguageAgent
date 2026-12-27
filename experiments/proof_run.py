"""Launcher for the evidence disclosure study."""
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
from .coref_multi import sha
from .proof_data import prepare, PREVIOUS, GUM_COMMIT, order as shuffled
from .coref_proof import trial, LEVELS
from .coref import canonical


def lock(opts):
    docs,plan=prepare(opts.lab,opts.external,opts.prior)
    code=("coref.py","coref_run.py","coref_multi.py","coref_feedback.py","coref_proof.py",
          "proof_data.py","proof_run.py","proof_plan.md","proof_score.py","memr3_state.py")
    sources={s:sha((ROOT/"experiments"/s).read_bytes()) for s in code}
    settings=dict(docs=plan,sources=sources,upstream=UPSTREAM,prior=PREVIOUS,gum=GUM_COMMIT,python=sys.version)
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
    cli.add_argument("--prior",type=Path,default=ROOT/"runs")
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
        order=shuffled(LEVELS,f"judges/{key}/{t}")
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
