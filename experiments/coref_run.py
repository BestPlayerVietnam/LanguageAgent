"""Run from the project root with python -m experiments.coref_run."""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import threading
import time
from pathlib import Path

import requests

from languageagent.engine import UPSTREAM, load_loop
from .coref import MODEL, canonical, digest, payload, sample, split_document, trajectory

ROOT = Path(__file__).resolve().parents[1]
HOST = 'https://routerai.ru/api/v1/'
STOP = threading.Event()


def write_new(file, obj):
    data = canonical(obj)
    if file.exists():
        if file.read_bytes() != data:
            raise ValueError("Locked record changed: " + file.name)
        return
    tmp = file.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.rename(file)


def freeze(source, run):
    docs, plan = {}, {}
    for file in sorted(source.glob("*.json")):
        raw = file.read_bytes()
        doc, _ = split_document(json.loads(raw.decode("utf-8-sig")))
        docs[file.stem] = doc
        plan[file.stem] = dict(sha256=digest(raw), **sample(file.stem,len(doc.spans)))
    if len(docs)!=12 or len({d.text for d in docs.values()})!=12:
        raise ValueError("Expected twelve distinct documents")
    sources = {str(f.relative_to(ROOT).as_posix()):digest(f.read_bytes()) for f in [
        ROOT/"experiments"/name for name in
        ("coref.py","coref_run.py","memr3_state.py","coref_protocol.md","coref_score.py")]}
    run.mkdir(exist_ok=True, parents=True)
    lock = dict(upstream=UPSTREAM, docs=plan, sources=sources, python=sys.version)
    write_new(run/"lock.json",lock)
    print("Lock", digest(canonical(lock)),flush=True)
    return docs, plan


def route():
    url = HOST+"models/"+MODEL+"/endpoints"
    response = requests.get(url,allow_redirects=False,timeout=30)
    response.raise_for_status()
    item = next(p for p in response.json()['data']['endpoints'] if p['tag']=='deepinfra')
    if item["status"]!=0 or item["quantization"]!="bf16" or item["context_length"]<100000:
        raise RuntimeError("Pinned model unavailable")
    return {k:item[k] for k in ["tag","provider_name","quantization","context_length"]}


def get_event(directory, step, body, loop, session):
    path = directory / (step+".json")
    key = digest(canonical(body))
    if path.exists():
        event = json.loads(path.read_bytes())
        if event["request"]!=key:
            raise ValueError("Cannot replay different request")
        return event
    saved = {}

    def send(incoming):
        # Strip only verified host additions. No workspace context crosses the gateway.
        if incoming[:2] != body['messages'] or any(not m["content"].startswith(("[System task message]","[CONTEXT_FACTS]")) for m in incoming[2:]):
            raise ValueError("Unrecognized wrapper")
        for attempt in range(4):
            if STOP.is_set():
                raise RuntimeError("Stopped")
            try:
                start = time.perf_counter()
                res = session.post(HOST+"chat/completions",json=body,
                    headers={"Authorization":"Bearer "+os.environ["ROUTERAI_API_KEY"]},
                    timeout=(15,120), allow_redirects=False)
                code = res.status_code
                if code==200:
                    obj = res.json()
                    if 'choices' not in obj or not obj['choices']:
                        code = int(obj.get("error",{}).get("code",502))
                    else:
                        if obj.get('model')!=MODEL or obj.get('provider','').casefold()!='deepinfra':
                            print("Unexpected route",obj.get('model'),obj.get('provider'),flush=True)
                            raise RuntimeError("Unverified response identity")
                        c = obj["choices"][0]
                        usage = obj["usage"]
                        saved.update(request=key, step=step, generation=obj['id'], model=obj['model'],
                                     provider=obj['provider'], raw=c['message'].get('content'),
                                     finish=c.get('finish_reason'), prompt=usage['prompt_tokens'],
                                     completion=usage['completion_tokens'], elapsed=round(time.perf_counter()-start,3))
                        write_new(path, saved)
                        return saved['raw'] or " ", {}
            except (requests.RequestException, ValueError) as exc:
                code = type(exc).__name__
            with (directory/"failures.log").open('a',encoding="ascii") as fh:
                print(step,attempt+1,code,file=fh)
            if isinstance(code,int) and code not in (408,409,429,500,502,503,504,520,524):
                raise RuntimeError("Request refused: "+str(code))
            if attempt<3:
                time.sleep(2**(attempt+1))
        raise RuntimeError("Transport exhausted: "+str(code))

    # Use the real upstream one-turn loop, one isolated root per inference.
    loop([dict(m) for m in body["messages"]],send,MODEL,task_id="coref")
    if not saved:
        raise RuntimeError("Empty checkpoint")
    return saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","pilot","main","replay"))
    p.add_argument("source",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--paid",action="store_true")
    p.add_argument("--workers",type=int,default=6)
    opts=p.parse_args()
    docs, plan = freeze(opts.source,opts.run)
    if opts.mode=="freeze":
        return
    replay=opts.mode=="replay"
    if not replay:
        if not opts.paid or not os.environ.get("ROUTERAI_API_KEY"):
            p.error("Live mode requires --paid and ROUTERAI_API_KEY")
        loop = load_loop(ROOT/"modules/ouroboros")
        write_new(opts.run/"route.json",route())
    else:
        loop = None
    if opts.mode=='main' and not all((opts.run/"pilot"/name/str(v['pilot'][0])/'result.json').is_file() for name,v in plan.items()):
        p.error("Complete the pilot first")
    def task(job):
        mode,name,target=job
        d=opts.run/mode/name/str(target)
        d.mkdir(exist_ok=True,parents=True)
        with requests.Session() as session:
            def call(step,kind,msgs):
                if replay and not (d/(step+".json")).is_file():
                    raise FileNotFoundError("Missing checkpoint")
                return get_event(d,step,payload(kind,msgs),loop,session)
            result=trajectory(docs[name].view(target),call)
            write_new(d/"result.json",result)
    jobs=[(m,name,info[m][i]) for m in (("pilot","main") if replay else (opts.mode,))
          for i in range(len(next(iter(plan.values()))[m])) for name,info in plan.items()]
    started=time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=opts.workers) as ex:
        todo=[ex.submit(task,job) for job in jobs]
        try:
            for k, fut in enumerate(cf.as_completed(todo),1):
                fut.result()
                if k%12==0 or k==1:
                    print(k,'/',len(todo),round(time.monotonic()-started,1),'s',flush=True)
        except BaseException:
            STOP.set()
            for fut in todo:
                fut.cancel()
            raise


if __name__=="__main__":
    main()
