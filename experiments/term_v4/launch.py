"""Run a CPU-only replay once V2 has a successful audit. Do not schedule devices."""
import json
import os
import time
from experiments.term_v2 import queue
from . import run, source

STATE=queue.LOG/'p08-state.json'
REGISTRATION=queue.LOG/'p08-registration.json'


def ready():
    path=queue.STATE
    if not path.exists():
        return False
    state=source.v2.read(path)
    if state['phase']=='audit_error':
        raise RuntimeError("V2 audit failed")
    if state['phase']!='complete':
        return False
    if state['failed'] or state['running'] or state['waiting'] or set(state['finished'])!=set(source.MODELS):
        raise ValueError("Inconsistent V2 state")
    summary=source.v2.read(source.v2.SERIES/'scores.json')
    if set(summary['models'])!=set(source.MODELS) or summary['documents']!=79:
        raise ValueError("V2 scores incomplete")
    return True


def launch():
    import fcntl
    if not __debug__:
        raise RuntimeError("Enable assertions")
    queue.LOG.mkdir(parents=True,exist_ok=True)
    with (queue.LOG/'p08.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if STATE.exists() or REGISTRATION.exists() or (source.ROOT/'train').exists():
            raise FileExistsError("A full V4 run is already present")
        spec=run.specification('train')
        source.v2.save(REGISTRATION,spec)
        signature=source.v2.raw_hash(REGISTRATION)
        def check():
            if signature!=source.v2.raw_hash(REGISTRATION) or spec!=run.specification('train'):
                raise ValueError("Protocol changed")
        def mark(phase,detail=''):
            state=dict(phase=phase,pid=os.getpid(),registration=signature,updated=int(time.time()),
                       detail=detail)
            tmp=STATE.with_suffix('.tmp')
            tmp.write_text(json.dumps(state,sort_keys=True))
            tmp.replace(STATE)
        try:
            print("REGISTERED",signature,flush=True)
            while not ready():
                mark("waiting_v2")
                time.sleep(queue.INTERVAL)
            check()
            mark("verifying")
            source.export(False)
            check()
            mark("running")
            run.run('train')
            mark("auditing")
            run.run('train',replay=True)
            mark("complete")
        except Exception as exc:
            mark("blocked",str(exc))
            raise


if __name__=='__main__':
    launch()
