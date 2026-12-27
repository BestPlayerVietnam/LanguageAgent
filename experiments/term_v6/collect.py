"""Run one stage of V6. A separate supervisor handles scoring and admission."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from . import bank as b, worker


def main(phase,resume):
    import fcntl
    if not __debug__ or phase not in b.PHASES:
        raise ValueError('Unknown stage')
    with (b.LOG/'p11-bank.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if b.STATE.exists():
            prev = b.read(b.STATE)
            if any(Path('/proc',str(pid)).exists() for pid in prev['running'].values()):
                raise RuntimeError('Live V6 workers')
            if prev['stage']==phase and not resume:
                raise RuntimeError('Check previous stage before resume')
        if phase=='extension':
            from .analysis import gate
            gate()
        b.save(b.REG,b.manifest())
        reg = b.verify()
        signed = b.sha(b.REG)
        waiting = set(b.MODELS)
        procs,done,failed = {},{},{}
        def mark(status):
            obj = dict(pid=os.getpid(),stage=phase,phase=status,registration=signed,
                       pending=sorted(waiting),failed=failed,verified=done,updated=int(time.time()),
                       running={k:v.pid for k,v in procs.items()})
            tmp = b.STATE.with_suffix('.tmp')
            tmp.write_text(json.dumps(obj,sort_keys=True))
            tmp.replace(b.STATE)
        def finish(m):
            path = b.sealed(m,phase)
            if b.read(path)!=b.summary(m,phase):
                raise ValueError('Invalid seal')
            done[m] = b.sha(path)
        try:
            for m in b.MODELS:
                if b.sealed(m,phase).exists():
                    if not resume:
                        raise FileExistsError(m)
                    finish(m)
                    waiting.remove(m)
            print('REGISTERED',phase,signed,reg['devices'],flush=True)
            while waiting or procs:
                mark('running')
                for m,proc in list(procs.items()):
                    rc = proc.poll()
                    if rc is None:
                        continue
                    del procs[m]
                    if rc:
                        failed[m] = rc
                    else:
                        finish(m)
                for m in b.MODELS:
                    if m not in waiting:
                        continue
                    try:
                        if not worker.available(m,reg['devices'][m]):
                            continue
                    except (sp.SubprocessError,OSError):
                        continue
                    if signed!=b.sha(b.REG) or reg!=b.verify():
                        raise ValueError('Registration changed')
                    path = b.LOG/('p11-'+phase+'-'+b.queue.NAMES[m]+'.log')
                    cmd = [sys.executable,'-B','-u','-m','experiments.term_v6.worker',m,phase]
                    with path.open('a' if resume else 'x') as out:
                        procs[m] = sp.Popen(cmd,stdout=out,stderr=sp.STDOUT,stdin=sp.DEVNULL,
                                            start_new_session=True)
                    waiting.remove(m)
                    print('START',m,procs[m].pid,flush=True)
                    mark('running')
                mark('running')
                if waiting or procs:
                    time.sleep(20)
            if failed or set(done)!=set(b.MODELS):
                raise RuntimeError(str(failed))
            if b.verify()!=reg or signed!=b.sha(b.REG):
                raise ValueError('Registration changed')
            mark('complete')
            b.save(b.ROOT/phase/'bank.json',dict(stage=phase,registration=signed,verified=done))
            print('AUDITED',phase,signed,flush=True)
        except Exception:
            mark('blocked')
            raise


if __name__=='__main__':
    main(sys.argv[1],'--resume' in sys.argv[2:])
