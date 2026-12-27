"""Start one offline V3 suite after V2 passes its own queue and audit."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.term_v2 import queue as previous
from . import run


def ready():
    if not previous.STATE.exists():
        return False
    phase = run.read(previous.STATE)["phase"]
    if phase.endswith("_error"):
        raise RuntimeError(f"V2 stopped: {phase}")
    if phase != "complete":
        return False
    report = run.read(run.v2.SERIES / "scores.json")
    if report["documents"] != 79 or set(report["models"]) != set(run.MODELS):
        raise ValueError("Incomplete V2 audit")
    return True


def command(name, cards, pool, resume):
    cmd = [sys.executable, "-B", "-u", "-m", "experiments.term_v3.run",
           name, ",".join(map(str, cards)), "--pool", pool]
    return cmd + (["--resume"] if resume else [])


def launch(pool, resume):
    import fcntl
    log = Path(".local/logs")
    log.mkdir(exist_ok=True, parents=True)
    tag = run.SERIES[pool].name
    state = log / f"{tag}-state.json"
    with (log / "p06.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not ready():
            raise RuntimeError("Wait for successful V2 completion before starting V3")
        if state.exists() and not resume:
            raise FileExistsError("Prior run exists, inspect before using --resume")
        for series in run.SERIES.values():
            prior = log / f"{series.name}-state.json"
            if prior.exists() and any(Path(f"/proc/{pid}").exists()
                                      for pid in run.read(prior)["running"].values()):
                raise RuntimeError("An existing V3 worker is alive")
        allocation = previous.devices()
        specs = {m: run.descriptor(m, allocation[m], pool) for m in run.MODELS}
        pending, workers, done, failed = set(run.MODELS), {}, set(), {}
        for m in run.MODELS:
            folder = run.SERIES[pool] / m
            if not folder.exists():
                continue
            if not resume or run.read(folder / "launch.json") != specs[m]:
                raise RuntimeError(f"Incompatible existing run for {m}")
            if (folder / "complete.json").exists():
                if run.read(folder / "complete.json")["n"] != 79:
                    raise ValueError("Incomplete document count")
                pending.remove(m)
                done.add(m)

        def update(phase):
            import json
            data = dict(phase=phase, pid=os.getpid(), updated=int(time.time()),
                        running={m: p.pid for m, p in workers.items()}, pending=sorted(pending),
                        finished=sorted(done), failed=failed, devices=allocation)
            tmp = state.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(state)

        while pending or workers:
            for m, proc in list(workers.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                del workers[m]
                result = run.SERIES[pool] / m / "complete.json"
                if rc == 0 and result.is_file() and run.read(result)["n"] == 79:
                    done.add(m)
                else:
                    failed[m] = rc
            try:
                free = previous.free_cards() if pending else set()
            except (subprocess.SubprocessError, OSError):
                free = set()
            for m in run.MODELS:
                if m not in pending or not {i // 2 for i in allocation[m]} <= free:
                    continue
                if run.sources() != specs[m]["code"]:
                    raise RuntimeError("V3 source changed while waiting")
                logfile = log / f"{tag}-{previous.NAMES[m]}.log"
                with logfile.open("a" if resume else "x") as stream:
                    workers[m] = subprocess.Popen(command(m, allocation[m], pool, resume),
                                                  stdout=stream, stderr=subprocess.STDOUT,
                                                  stdin=subprocess.DEVNULL, start_new_session=True)
                pending.remove(m)
                update("running")
            update("running")
            if pending or workers:
                time.sleep(previous.INTERVAL)
        if failed:
            update("worker_error")
            raise RuntimeError(str(failed))
        update("auditing")
        try:
            subprocess.run([sys.executable, "-B", "-m", "experiments.term_v3.score",
                            "--pool", pool], check=True)
        except Exception:
            update("audit_error")
            raise
        update("complete")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pool", choices=run.SERIES, default="pool")
    args = parser.parse_args()
    launch(args.pool, args.resume)
