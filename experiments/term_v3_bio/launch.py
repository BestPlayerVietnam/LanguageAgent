"""One-shot BIO queue. The original V3 schedule and artifacts remain read-only."""
import argparse
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

from . import run


def ready():
    path = run.LOG/"p06-state.json"
    handoff = run.LOG/"p06-handoff.json"
    if handoff.exists():
        state = run.read(handoff)
        if state["phase"] == "blocked":
            raise RuntimeError("ID handoff blocked")
        if state["registration"] != run.sha(run.ID_REGISTRATION):
            raise ValueError("ID registration changed")
    if not path.exists():
        return False
    state = run.read(path)
    if state["phase"].endswith("_error"):
        raise RuntimeError("V3-ID needs recovery")
    if state["phase"] != "complete":
        return False
    if handoff.exists() and run.read(handoff)["phase"] != "complete":
        return False
    summary = run.read(run.PARENT/"scores.json")
    if (state["failed"] or state["running"] or state["pending"]
            or set(state["finished"]) != set(run.MODELS)
            or summary["documents"] != 79 or set(summary["models"]) != set(run.MODELS)
            or summary["pool"] != "pool"):
        raise ValueError("Incomplete ID audit")
    return True


def command(model, resume):
    cmd = [sys.executable, "-B", "-u", "-m", "experiments.term_v3_bio.run", model]
    return cmd + (["--resume"] if resume else [])


def launch(resume):
    import fcntl
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run.LOG.mkdir(parents=True, exist_ok=True)
    with (run.LOG/"p07-bio.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if run.STATE.exists():
            if not resume:
                raise FileExistsError("An existing BIO run is registered")
            prior = run.read(run.STATE)
            if prior["phase"] == "complete" or any(Path("/proc", str(pid)).exists()
                                                    for pid in prior["running"].values()):
                raise RuntimeError("Complete or active BIO run")
        if not resume and (run.REGISTRATION.exists() or run.SERIES.exists()):
            raise FileExistsError("Existing registration or BIO ledger")
        reg = run.registration()
        run.save(run.REGISTRATION, reg)
        signature = run.sha(run.REGISTRATION)
        pending = set(run.MODELS)
        workers, failed, finished = {}, {}, set()

        def update(phase, detail=""):
            state = dict(phase=phase, pid=os.getpid(), updated=int(time.time()), detail=detail,
                         registration=signature, devices=reg["devices"], pending=sorted(pending),
                         running={m:proc.pid for m,proc in workers.items()},
                         failed=failed, finished=sorted(finished))
            tmp = run.STATE.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, sort_keys=True))
            tmp.replace(run.STATE)

        try:
            print("REGISTERED", signature, reg["devices"], len(reg["arms"]), flush=True)
            while not ready():
                update("waiting_id")
                time.sleep(run.queue.INTERVAL)
            if reg != run.registration() or signature != run.sha(run.REGISTRATION):
                raise ValueError("BIO or ID sources changed")
            specs = {m: run.descriptor(m) for m in run.MODELS}
            for m in run.MODELS:
                base = run.SERIES/m
                if not base.exists():
                    continue
                if not resume or run.read(base/"launch.json") != specs[m]:
                    raise RuntimeError("Incompatible existing run")
                if (base/"complete.json").exists():
                    if run.read(base/"complete.json")["n"] != 79:
                        raise ValueError("Incomplete document count")
                    pending.remove(m)
                    finished.add(m)
            print("ID audit complete. Waiting for assigned devices.", flush=True)
            while pending or workers:
                for m, proc in list(workers.items()):
                    rc = proc.poll()
                    if rc is None:
                        continue
                    del workers[m]
                    path = run.SERIES/m/"complete.json"
                    if rc == 0 and path.is_file() and run.read(path)["n"] == 79:
                        finished.add(m)
                    else:
                        failed[m] = rc
                try:
                    free = run.queue.free_cards() if pending else set()
                except (sp.SubprocessError, OSError):
                    free = set()
                for m in run.MODELS:
                    if m not in pending or not {i//2 for i in reg["devices"][m]} <= free:
                        continue
                    if run.descriptor(m) != specs[m]:
                        raise RuntimeError("Source or runtime drift")
                    logfile = run.LOG/f"p07-bio-{run.queue.NAMES[m]}.log"
                    with logfile.open("a" if resume else "x") as stream:
                        workers[m] = sp.Popen(command(m, resume), stdout=stream, stderr=sp.STDOUT,
                                              stdin=sp.DEVNULL, start_new_session=True)
                    pending.remove(m)
                    update("running")
                    print("START", m, workers[m].pid, flush=True)
                update("running")
                if pending or workers:
                    time.sleep(run.queue.INTERVAL)
            if failed or finished != set(run.MODELS):
                raise RuntimeError(f"BIO worker failures: {failed}")
            update("auditing")
            sp.run([sys.executable,"-B","-u","-m","experiments.term_v3_bio.score"], check=True)
            update("complete")
        except Exception as exc:
            update("blocked", str(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    launch(parser.parse_args().resume)
