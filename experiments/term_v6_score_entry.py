"""Supply the missing route import to the already registered V6 score worker.

The registered sources, model tapes, scoring function and promotion rules stay
unchanged. This entry point can only recover the specific import failure.
"""
import argparse
import os
from pathlib import Path
import tempfile
import time

from experiments.term_v6 import analysis as a, bank as b, launch, redeploy, route


def bind():
    if "route" not in a.work.__code__.co_names or getattr(a,"route",route) is not route:
        raise RuntimeError("Unexpected routing implementation")
    a.route = route


# Both fork and spawn workers resolve the exact registered routing module.
bind()


def identity():
    if (not __debug__ or b.read(a.REG)!=a.manifest() or
            a.route is not a.study.route):
        raise RuntimeError("Protocol or import mismatch")
    return dict(registration=b.sha(a.REG),entry=b.sha(Path(__file__)),
                route=b.sha(Path(route.__file__)),analysis=b.sha(Path(a.__file__)))


def verify_one(name):
    """Run the actual worker with only the output directory redirected."""
    from experiments.term_v6_precheck import OUT
    root = b.ROOT
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp/"bank").symlink_to((root/"bank").resolve(),target_is_directory=True)
        try:
            b.ROOT = tmp
            model, sha = a.work((name,"pilot"))
            if model!=name or sha!=b.sha(OUT/name/"rows.json"):
                raise RuntimeError("Different pilot replay")
        finally:
            b.ROOT = root
    return name,sha


def verify():
    from experiments.term_v6_precheck import MODELS, OUT
    signature = identity()
    verified = a.source.jobs(MODELS,verify_one,3)
    if identity()!=signature or verified!=b.read(OUT/"descriptive.json")["rows"]:
        raise RuntimeError("Replay or registration mismatch")
    b.save(OUT/"score-entry.json", dict(**signature,rows=verified))
    print("verified registered worker",verified,flush=True)


def eligible(state,signature):
    return (state.get("registration")==signature and state.get("phase")=="blocked"
            and state.get("detail")=="NameError name 'route' is not defined"
            and state.get("completed")=={})


def recover():
    """Never stop a queue, retry inference or alter a completed audit."""
    import fcntl
    from experiments.term_v6_precheck import OUT
    signature = identity()
    proof = b.read(OUT/"score-entry.json")
    if (not signature.items()<=proof.items() or
            proof["rows"]!=b.read(OUT/"descriptive.json")["rows"]):
        raise RuntimeError("Missing import-fix verification")
    with (b.LOG/"p11r-score-entry.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt = dict(**proof,pid=os.getpid())
        print("waiting for registered analysis",receipt,flush=True)
        while True:
            state = b.read(a.STATE)
            if eligible(state,signature["registration"]):
                break
            if state["registration"]!=signature["registration"]:
                raise RuntimeError("Analysis changed")
            if state["phase"] in ("pilot_only","complete","blocked","collecting_extension","auditing"):
                print("no recovery",state["phase"],flush=True)
                return
            if not Path("/proc",str(state["pid"])).is_dir():
                raise RuntimeError("No matching failure record")
            time.sleep(2)
        # Wait until the old supervisor releases its exclusive analysis lock.
        with (b.LOG/"p11r-analysis.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if identity()!=signature or b.read(a.STATE)!=state:
                raise RuntimeError("Another process changed the analysis")
            if (b.ROOT/"pilot"/"audited.json").exists() or b.read(redeploy.STATE)["stage"]!="pilot":
                raise RuntimeError("Pilot is no longer awaiting scoring")
            a.inputs_signature("pilot")
            b.save(OUT/"import-recovery.json",dict(**receipt,prior=state))
        print("resuming unchanged registered supervisor",flush=True)
        launch.supervise()


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("verify","recover"))
    args = p.parse_args()
    (verify if args.action=="verify" else recover)()
