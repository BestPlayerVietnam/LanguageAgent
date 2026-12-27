"""Bounded local JSON RPC. Only the scheduler thread ever touches the engine."""
from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import os
import queue
import signal
import socket
import socketserver
import threading
import time
import traceback

LIMIT = 16 << 20
VERSIONS = ("v1", "v2", "v3", "v3-bio", "v6")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def encode(obj):
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode() + b"\n"
    if len(raw) > LIMIT:
        raise ValueError("RPC frame too large")
    return raw


def decode(f):
    b = f.readline(LIMIT+1)
    if len(b) > LIMIT or not b.endswith(b"\n"):
        raise ValueError("Truncated or oversized frame")
    return json.loads(b)


def rpc(path, command="info", *, timeout=3600, **kwargs):
    payload = dict(command=command, **kwargs)
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(timeout)
        s.connect(str(path))
        s.sendall(encode(payload))
        with s.makefile("rb") as f:
            reply = decode(f)
    if "error" in reply:
        raise RuntimeError(reply["error"])
    if reply["request"] != digest(payload):
        raise ValueError("Unmatched server reply")
    return reply["data"]


def generate(path, info, stream, queries, mode="shared"):
    reply = rpc(path, mode, server=digest(info), stream=stream, queries=queries)
    if len(reply) != len(queries):
        raise ValueError("Incomplete batch")
    return reply


def arguments(stream, queries):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    params = [SamplingParams(temperature=0, seed=42, max_tokens=4096 if stream=="v1" else 8192,
              structured_outputs=StructuredOutputsParams(**{
                  k: q[k] for k in ("grammar", "regex") if k in q})) for q in queries]
    return dict(messages=[q["messages"] for q in queries], sampling_params=params,
                use_tqdm=False, chat_template_kwargs={"enable_thinking": False})


def result(item):
    answer, = item.outputs
    if item.prompt_token_ids is None or answer.finish_reason not in ("stop", "length"):
        raise RuntimeError("Incomplete inference")
    return dict(output=answer.text, finish=answer.finish_reason, tokens=len(answer.token_ids),
                prompt_tokens=len(item.prompt_token_ids), input_hash=digest(list(item.prompt_token_ids)),
                output_hash=digest(list(answer.token_ids)), cached=getattr(item, "num_cached_tokens", 0) or 0)


@dataclass
class Job:
    command: str
    stream: str = ""
    queries: list = field(default_factory=list)
    ready: threading.Event = field(default_factory=threading.Event)
    pos: int = 0
    count: int = 0
    error: str = ""

    def __post_init__(self):
        self.data = [None] * len(self.queries)

    def put(self, ix, item):
        if self.data[ix] is not None:
            raise RuntimeError("Duplicate completion")
        self.data[ix] = result(item)
        self.count += 1


class Scheduler:
    def __init__(self, llm, seqs):
        self.llm = llm
        self.limit = 2*seqs
        self.quantum = seqs
        self.waiting = deque()
        self.pending = {}
        self.peak = 0
        self.steps = self.mixed_steps = self.finished = 0

    def stats(self):
        return dict(peak_outstanding=self.peak, steps=self.steps,
                    mixed_steps=self.mixed_steps, finished=self.finished)

    def tick(self):
        room = min(self.quantum, self.limit-len(self.pending))
        while self.waiting and room:
            job = self.waiting.popleft()
            take = min(len(job.queries)-job.pos, room)
            batch = job.queries[job.pos:job.pos+take]
            ids = self.llm.enqueue_chat(**arguments(job.stream, batch))
            if len(ids) != take:
                raise RuntimeError("Engine did not accept batch")
            # vLLM 0.30 enqueue_chat returns internal (salted) IDs. Completion
            # events carry external IDs. Resolve using live state, never FIFO.
            states = self.llm.llm_engine.output_processor.request_states
            for internal in ids:
                key = states[internal].external_req_id
                if key in self.pending:
                    raise RuntimeError("Duplicate active request ID")
                self.pending[key] = job, job.pos
                job.pos += 1
            if job.pos < len(job.queries):
                self.waiting.append(job)
            room -= take
        if self.pending:
            self.peak = max(self.peak, len(self.pending))
            self.steps += 1
            self.mixed_steps += int(len({j.stream for j, _ in self.pending.values()}) > 1)
            for item in self.llm.llm_engine.step():
                if item.finished:
                    job, ix = self.pending.pop(item.request_id)
                    job.put(ix, item)
                    self.finished += 1
                    if job.count == len(job.queries):
                        job.ready.set()

    def exclusive(self, job):
        if self.pending or self.waiting:
            job.error = "Benchmark requires an idle engine"
        elif job.command == "reset":
            if self.llm.llm_engine.reset_prefix_cache() is False:
                job.error = "Could not reset prefix cache"
            job.data = True
        else:
            out = self.llm.chat(**arguments(job.stream, job.queries))
            for ix, item in zip(range(len(job.queries)), out, strict=True):
                job.put(ix, item)
            self.finished += len(out)
        job.ready.set()


def serve(path, llm, info, idle):
    engine = Scheduler(llm, info["engine"]["max_num_seqs"])
    jobs = queue.Queue(maxsize=64)
    capacity = threading.BoundedSemaphore(64)
    stop = threading.Event()
    identity = digest(info)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(60)
            try:
                req = decode(self.rfile)
                cmd = req["command"]
                if cmd == "info":
                    data = info
                elif cmd == "stats":
                    data = engine.stats()
                else:
                    if req["server"] != identity or stop.is_set():
                        raise ValueError("Server changed or draining")
                    if cmd != "shared" and not (info["bench"] and cmd in ("reset", "legacy")):
                        raise ValueError("Unavailable command")
                    job = Job(cmd, req.get("stream"), req.get("queries", []))
                    if cmd != "reset" and (job.stream not in VERSIONS or not 1 <= len(job.queries) <= 256
                            or any(("regex" in q) == ("grammar" in q) or not q.get("messages")
                                   for q in job.queries)):
                        raise ValueError("Invalid constrained batch")
                    if not capacity.acquire(blocking=False):
                        raise RuntimeError("Engine queue full")
                    try:
                        jobs.put_nowait(job)
                        job.ready.wait()
                    finally:
                        capacity.release()
                    if job.error:
                        raise RuntimeError(job.error)
                    data = job.data
                raw = encode(dict(request=digest(req), data=data))
            except Exception as e:
                raw = encode(dict(error=repr(e)))
            self.wfile.write(raw)

    class Server(socketserver.ThreadingUnixStreamServer):
        request_queue_size = 64
        daemon_threads = True

    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    os.umask(0o077)
    with Server(str(path), Handler) as server:
        os.chmod(path, 0o600)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        last = time.monotonic()
        active = []
        try:
            while True:
                busy = bool(engine.pending or engine.waiting)
                if not busy and jobs.empty() and (stop.is_set() or time.monotonic()-last > idle):
                    break
                try:
                    job = jobs.get(timeout=0 if busy else 0.25)
                except queue.Empty:
                    if not busy:
                        continue
                else:
                    active.append(job)
                    if job.command == "shared" and info["policy"] == "dynamic":
                        engine.waiting.append(job)
                    else:
                        engine.exclusive(job)
                engine.tick()
                last = time.monotonic()
                active = [j for j in active if not j.ready.is_set()]
        except BaseException:
            traceback.print_exc()
            raise
        finally:
            stop.set()
            server.shutdown()
            while not jobs.empty():
                active.append(jobs.get_nowait())
            for j in active:
                if not j.ready.is_set():
                    j.error = "Engine stopped. Consult owner log."
                    j.ready.set()
            path.unlink(missing_ok=True)
            print("shutdown", engine.stats(), flush=True)
