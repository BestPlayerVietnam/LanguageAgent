"""Restore V2's process-local Gemma compatibility layer and orderly engine shutdown."""
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from . import critic,launch
from .inference import b,engine,MODELS
from .data import ROOT

G = b.v2.GEMMA


def execute(name,devices):
    critic.checked()
    path = ROOT/name
    if launch.finished(ROOT,name):
        raise RuntimeError("Already sealed")
    llm,runtime = engine(name,devices)
    try:
        b.save(path/"runtime.json",dict(model=name,devices=devices,runtime=runtime,registration=b.sha(critic.REG)))
        b.save(path/"answers.json",critic.replay(name,llm))
        critic.seal(name)
        print("verified",name,flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


def recover():
    import fcntl
    with (ROOT/"recovery.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        critic.checked()
        log = b.LOG/("p13-"+G+".log")
        state = ROOT/"state.json"
        s = b.read(state)
        if (s["failed"]!={G:1} or G in s["running"] or
            "AttributeError: 'Linear' object has no attribute 'quant_method'" not in log.read_text()
            or (ROOT/G/"runtime.json").exists() or any((ROOT/G/"tape").glob("*"))):
            raise RuntimeError("Not the recorded pre-inference Gemma failure")
        b.save(ROOT/"deployment.json",dict(wrapper=b.sha(Path(__file__)),
               compatibility=b.sha(Path("experiments/ascend_gemma.py")),registration=b.sha(critic.REG),
               failure=b.sha(log),original_queue=s["pid"],device=6))
        while 6 not in launch.free():
            time.sleep(10)
        with (b.LOG/"p13-gemma-bf16.log").open("xb") as out:
            sp.run([sys.executable,"-B","-u","-m","experiments.term_v7.compat",G,"6"],
                   stdout=out,stderr=sp.STDOUT,check=True)
        critic.seal(G)
        while b.read(state)["running"]:
            if not Path("/proc",str(s["pid"])).is_dir():
                raise RuntimeError("Unclean exit")
            time.sleep(10)
        prev = b.read(state)
        if prev["phase"]!="blocked" or prev["failed"]!={G:1} or not all(
                launch.finished(ROOT,m) for m in MODELS[:-1]):
            raise RuntimeError("Unexpected prior results")
        b.save(ROOT/"previous_queue.json",prev)
        while Path("/proc",str(s["pid"])).is_dir():
            time.sleep(2)
        launch.queue(ROOT,"p13","experiments.term_v7.compat")


if __name__=="__main__" and sys.argv[1:2]==[G]:
    os.environ["LA_GEMMA_BF16"]="1"
if __name__ in ("__main__","__mp_main__") and os.environ.get("LA_GEMMA_BF16")=="1":
    from experiments.ascend_gemma import GemmaFinder,MODULE,ATTN
    if MODULE in sys.modules or ATTN in sys.modules:
        raise RuntimeError("Install guard before Ascend")
    sys.meta_path.insert(0,GemmaFinder())

if __name__=="__main__":
    if sys.argv[1:]==["--recover"]:
        recover()
    else:
        execute(sys.argv[1],list(map(int,sys.argv[2:])))
