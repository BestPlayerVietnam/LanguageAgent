"""Persist the V6 decision on the node. Never infer a pass from partial scores."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from . import analysis as a, bank as b, redeploy


def supervise():
    import fcntl
    if not __debug__:
        raise RuntimeError('Require assertions')
    with (b.LOG/'p11r-analysis.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reg = a.manifest()
        b.save(a.REG,reg)
        signature = b.sha(a.REG)
        done = {}
        def mark(phase,**details):
            state = dict(phase=phase,pid=os.getpid(),registration=signature,completed=done,
                         updated=int(time.time()),**details)
            tmp = a.STATE.with_suffix('.tmp')
            tmp.write_text(json.dumps(state,sort_keys=True))
            tmp.replace(a.STATE)
            print(phase,details,flush=True)
        def verify():
            if b.sha(a.REG)!=signature or reg!=a.manifest():
                raise RuntimeError('V6 registration changed')
        def audit(phase):
            for i in range(2):
                verify()
                mark('scoring' if i==0 else 'auditing',stage=phase)
                current = a.compute(phase)
                if i==0:
                    first = current
                if current!=first:
                    raise ArithmeticError('Unstable replay')
            verify()
            done[phase] = first
            b.save(b.ROOT/phase/'audited.json',
                   dict(phase=phase,registration=signature,passes=2,scores=first))
        try:
            print('REGISTERED',signature,flush=True)
            mark('waiting_pilot')
            while not (b.ROOT/'pilot'/'bank.json').exists():
                s = b.read(redeploy.STATE)
                if (s['stage']!='pilot' or s['registration']!=reg['relocation'] or s['phase']=='blocked'
                        or s.get('failed') or not Path('/proc',str(s['pid'])).exists()):
                    raise RuntimeError('Check collection state')
                time.sleep(30)
            mark('waiting_v4')
            while True:
                s = b.read(a.v4.STATE)
                if s['phase']=='complete':
                    break
                if s['phase']=='blocked' or not Path('/proc',str(s['pid'])).exists():
                    raise RuntimeError('Check V4')
                time.sleep(30)
            audit('pilot')
            report = b.read(b.ROOT/'pilot'/'scores.json')
            if not a.passed(report):
                mark('pilot_only',reason='simultaneous_intervals')
                return
            a.gate()
            mark('collecting_extension')
            if not (b.ROOT/'extension'/'bank.json').exists():
                cmd = [sys.executable,'-B','-u','-m','experiments.term_v6.redeploy','extension']
                if b.read(redeploy.STATE)['stage']=='extension':
                    cmd.append('--resume')
                sp.run(cmd,check=True)
            audit('train')
            mark('complete')
        except Exception as exc:
            mark('blocked',detail=type(exc).__name__+' '+str(exc)[:240])
            raise


if __name__=='__main__':
    supervise()
