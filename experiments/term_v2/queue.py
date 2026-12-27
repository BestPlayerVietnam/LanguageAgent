"""One-shot Linux queue for the existing Ascend study. Start with the p04 environment."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess as sp
import sys
import time

from .run import MODELS5, PARENT, SERIES, read, sources, check_parent, raw_hash, settings
from experiments.ascend_team import validate

LOG = Path(".local/logs")
STATE = LOG/"p05-state.json"
NAMES = dict(zip(MODELS5, ("2", "4", "9", "g", "27")))
INTERVAL = 30


def network():
    import fcntl
    iface = next(l.split()[0] for l in Path("/proc/net/route").read_text().splitlines()[1:]
                 if l.split()[1] == "00000000")
    assert re.fullmatch("[a-zA-Z0-9._-]+", iface)
    assert (Path("/sys/class/net")/iface/"operstate").read_text().strip() == "up"
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        ip = socket.inet_ntoa(fcntl.ioctl(sock.fileno(), 0x8915, struct.pack("256s",iface.encode()))[20:24])
    return dict(HCCL_IF_IP=ip, HCCL_SOCKET_IFNAME=iface, GLOO_SOCKET_IFNAME=iface)


def devices():
    taken, selected = set(), {}
    for model in MODELS5:
        cfg = read(PARENT/model/"protocol.json")
        validate(cfg)
        cards = cfg["devices"]
        assert cfg["name"] == model and len(cards) == settings(model)["tensor_parallel_size"]
        assert all(type(x) is int and 0 <= x < 16 for x in cards)
        physical = {x//2 for x in cards}
        if physical & taken or len(physical) != len(cards):
            raise ValueError("Parent placement shares physical devices")
        selected[model] = cards
        taken |= physical
        folder = Path(os.environ["LA_MODELS"])/model
        assert raw_hash(folder/"download.manifest.json") == cfg["manifest"]
        assert (folder/"VERIFIED").read_text().strip() == cfg["manifest"]
    return selected


def parent_ready():
    for key in (*NAMES.values(), "score"):
        marker = LOG/f"p04-long-{key}.exit"
        if marker.is_file() and marker.read_text().strip() not in ("", "0"):
            raise RuntimeError(f"Parent failed: {key}")
        if not marker.is_file() or marker.read_text().strip() != "0":
            return False
    if not (PARENT/"scores.json").is_file():
        return False
    for name in MODELS5:
        check_parent(name)
    return True


def free_cards():
    out = sp.check_output(["npu-smi", "info"], timeout=30, text=True)
    return set(map(int,re.findall(r"No running processes found in NPU\s+(\d+)\s*\|",out)))


def update(phase, placements, workers, waiting, done, failed):
    obj = dict(phase=phase, updated=int(time.time()), devices=placements,
               running={n: job.pid for n,job in workers.items()}, waiting=sorted(waiting),
               finished=sorted(done), failed=failed, pid=os.getpid())
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True))
    tmp.replace(STATE)


def command(name, cards):
    return [sys.executable, "-B", "-u", "-m", "experiments.term_v2.run", name,
            ",".join(map(str,cards))]


def run(resume):
    import fcntl
    LOG.mkdir(parents=True, exist_ok=True)
    with (LOG/"p05.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _locked_run(resume)


def _locked_run(resume):
    if STATE.exists() and not resume:
        raise RuntimeError("Prior queue state present. Inspect before --resume")
    if resume and STATE.exists():
        for pid in read(STATE)["running"].values():
            if Path(f"/proc/{pid}").exists():
                raise RuntimeError("Worker still present")
    placements = devices()
    code = sources()
    done, jobs, failed = set(), {}, {}
    pending = set(MODELS5)
    print("Registered", placements, "waiting for all p04-long exit codes and audit", flush=True)
    while True:
        try:
            if parent_ready():
                break
        except Exception:
            update("parent_error", placements, jobs, pending, done, failed)
            raise
        update("waiting_parent", placements, jobs, pending, done, failed)
        time.sleep(INTERVAL)
    if sources() != code:
        raise RuntimeError("Research sources changed while queued")
    print("Parent passed. Launch on verified idle cards.", flush=True)
    while pending or jobs:
        for name, proc in list(jobs.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del jobs[name]
            finish = SERIES/name/"complete.json"
            if rc == 0 and finish.exists() and read(finish)["n"] == 79:
                done.add(name)
            else:
                failed[name] = rc
            print("Worker returned", name, rc, flush=True)
        if pending:
            try:
                free = free_cards()
            except (sp.SubprocessError, OSError):
                free = set()
            for name in MODELS5:
                if name not in pending:
                    continue
                folder = SERIES/name
                if (folder/"complete.json").exists() and resume:
                    pending.remove(name)
                    done.add(name)
                    continue
                cards = placements[name]
                if not {x//2 for x in cards} <= free:
                    continue
                task = command(name,cards)
                if folder.exists():
                    if not resume:
                        raise FileExistsError(folder)
                    task.append("--resume")
                env = os.environ.copy()
                if len(cards)>1:
                    env.update(network())
                f = LOG/f"p05-{NAMES[name]}.log"
                with f.open("a" if resume else "x") as stream:
                    jobs[name] = sp.Popen(task, env=env, stdout=stream, stderr=sp.STDOUT,
                                          stdin=sp.DEVNULL, start_new_session=True)
                pending.remove(name)
                print("Started",name,cards,jobs[name].pid,flush=True)
                update("running", placements, jobs, pending, done, failed)
        update("running", placements, jobs, pending, done, failed)
        if jobs or pending:
            time.sleep(INTERVAL)
    if failed or done != set(MODELS5):
        update("worker_error", placements, jobs, pending, done, failed)
        raise RuntimeError(str(failed))
    update("auditing", placements, jobs, pending, done, failed)
    try:
        sp.run([sys.executable,"-B","-u","-m","experiments.term_v2.score"],check=True)
    except Exception:
        update("audit_error", placements, jobs, pending, done, failed)
        raise
    update("complete", placements, jobs, pending, done, failed)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args().resume)
