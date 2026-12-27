"""Finish the existing V6 pilot twice and stop regardless of its measured quality."""
import json
import os
from pathlib import Path
import time

from experiments.term_v6_score_entry import a, b, identity, redeploy


def check():
    sig = identity()
    proof = b.read(b.ROOT.parent/"p11-precheck-qwen"/"score-entry.json")
    if not sig.items() <= proof.items():
        raise ValueError("Unverified scoring entry")
    collection = b.read(redeploy.STATE)
    if collection["stage"]!="pilot" or collection["registration"]!=b.sha(redeploy.REG):
        raise ValueError("Different collection")
    if b.read(a.v4.STATE)["phase"]!="complete":
        raise RuntimeError("V4 scores unavailable")
    return dict(**sig,supervisor=b.sha(Path(__file__)),scope="pilot_only",extension=False)


def finish(spec,mark):
    dest = b.ROOT/"pilot"
    while not (dest/"bank.json").exists():
        state = b.read(redeploy.STATE)
        if (state["stage"]!="pilot" or state["phase"]=="blocked" or state["failed"]
                or not Path("/proc",str(state["pid"])).is_dir()):
            raise RuntimeError("Check pilot collection")
        time.sleep(20)
    hashes = []
    for phase in ("scoring","auditing"):
        if check()!=spec:
            raise ValueError("Registered sources changed")
        mark(phase,stage="pilot")
        hashes.append(a.compute("pilot"))
    if hashes[0]!=hashes[1] or check()!=spec or hashes[0]!=b.sha(dest/"scores.json"):
        raise ValueError("Pilot replay mismatch")
    passed = a.passed(b.read(dest/"scores.json"))
    b.save(dest/"audited.json",dict(phase="pilot",registration=spec["registration"],
                                  passes=2,scores=hashes[0]))
    mark("pilot_only",completed={"pilot":hashes[0]},reason="user_stop_after_pilot",
         quality_criterion=passed)


def main():
    import fcntl
    spec = check()
    with (b.LOG/"p11r-analysis.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        prev = b.read(a.STATE)
        if (prev["registration"]!=spec["registration"] or prev["completed"]
                or prev["phase"] not in ("waiting_pilot","blocked","scoring","auditing")):
            raise RuntimeError("Not a pending pilot")
        b.save(b.LOG/"p11r-pilot-only.json",spec)
        def mark(phase,**detail):
            obj = dict(phase=phase,pid=os.getpid(),registration=spec["registration"],
                       completed={},updated=int(time.time()),extension=False)
            obj.update(detail)
            tmp = a.STATE.with_suffix(".tmp")
            tmp.write_text(json.dumps(obj,sort_keys=True))
            tmp.replace(a.STATE)
            print(obj,flush=True)
        try:
            mark("waiting_pilot")
            finish(spec,mark)
        except Exception as exc:
            mark("blocked",detail=type(exc).__name__+" "+str(exc)[:240])
            raise


if __name__=="__main__":
    main()
