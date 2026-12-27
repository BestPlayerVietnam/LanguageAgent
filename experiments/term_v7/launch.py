"""Run independent checks on the two known-good slots vacated by V6."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from .inference import b,MODELS,worker
from . import critic
from .data import ROOT

SLOTS = {2:MODELS[:3:2],6:MODELS[1:4:2]}


def save_state(path,value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value,sort_keys=True))
    pending.replace(path)


def free():
    return worker.idle_chips(sp.check_output(["npu-smi","info"],text=True,timeout=30))


def finished(dest,name):
    return (dest/name/"verified.json").is_file()


def queue(dest,prefix,module):
    import fcntl
    state = dest/"state.json"
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        running,failed = {},{}
        def report(stage):
            done = [m for m in MODELS if finished(dest,m)]
            save_state(state,dict(phase=stage,updated=int(time.time()),pid=os.getpid(),finished=done,
                                  running={m:p.pid for m,p in running.items()},failed=failed))
        if state.exists():
            old = b.read(state)
            if any(Path("/proc",str(pid)).exists() for pid in old["running"].values()):
                raise RuntimeError("Other workers still running")
        def start(m,devices):
            file = b.LOG/(prefix+"-"+m+".log")
            with file.open("ab") as out:
                p=sp.Popen([sys.executable,"-B","-u","-m",module,m,*map(str,devices)],
                           stdout=out,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True)
            running[m]=p
            print("started",m,devices,p.pid,flush=True)
            report("running")
        while True:
            for m,p in list(running.items()):
                if p.poll() is not None:
                    if p.returncode!=0 or not finished(dest,m):
                        failed[m]=p.returncode
                    del running[m]
            if not running and (failed or all(finished(dest,m) for m in MODELS)):
                report("blocked" if failed else "complete")
                if failed:
                    raise RuntimeError(str(failed))
                return
            if not b.sealed(MODELS[-1],"pilot").exists():
                report("waiting_v6")
                time.sleep(10)
                continue
            available = free()
            if not failed and MODELS[-1] not in running:
                for chip,sequence in SLOTS.items():
                    pending = [m for m in sequence if not finished(dest,m)]
                    if chip in available and pending and not set(sequence)&running.keys():
                        start(pending[0],[chip])
                if (not running and all(finished(dest,m) for m in MODELS[:-1])
                        and set(SLOTS)<=available):
                    start(MODELS[-1],list(SLOTS))
            report("running" if running else "waiting_devices")
            time.sleep(12)


if __name__=="__main__":
    b.verify()
    b.save(critic.REG,critic.manifest())
    critic.checked()
    print("sealed",b.sha(critic.REG),flush=True)
    queue(ROOT,"p13","experiments.term_v7.critic")
