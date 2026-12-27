"""Run independent train documents and harnesses against a single resident engine."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from experiments import term_team as team
from experiments.term_v3_bio import study as bio
from experiments.term_v6 import bank
from .hub import VERSIONS, generate, rpc

v2, v3 = bank.v2, bank.v3
ROOT = v3.ROOT/"p12-shared"/"runs"


class Ledger(v2.Ledger):
    """Keep the original 36-query block boundaries even when device batches overlap."""
    def __init__(self, path, endpoint, info, stream, mode="shared"):
        super().__init__(path, endpoint)
        self.stream, self.info, self.mode = stream, info, mode

    def generate(self, uid, items):
        replies = generate(self.llm, self.info, self.stream, [q for _, q in items], self.mode)
        block = {}
        for (ref, q), r in zip(items, replies, strict=True):
            block[ref] = dict(**q, id=uid, batch=self.index,
                              **{k: r[k] for k in ("output", "finish", "tokens", "prompt_tokens")})
        v2.save(self.path/f"{self.index:04d}.json.gz", block)
        self.records.update(block)
        self.index += 1

    def batch(self, uid, queries):
        for ref, q in queries.items():
            if ref != v2.p.digest([uid, q]):
                raise ValueError("Query identity mismatch")
        out = super().batch(uid, queries)
        for ref, rec in out.items():
            if (any(rec[k] != v for k, v in queries[ref].items()) or
                    rec["finish"] not in ("stop", "length") or
                    self.stream == "v1" and rec["tokens"] > 4096):
                raise ValueError("Invalid cached reply")
        return out

    def team_batch(self, tasks):
        # V1 slices the tagged request list before deduplication, including
        # different documents in the same 36-item block.
        entries = list(tasks.items())
        out = {}
        for i in range(0, len(entries), v2.BATCH):
            batch = entries[i:i+v2.BATCH]
            keys = {k: v2.p.digest([uid, q]) for k, (uid, q) in batch}
            new = {keys[k]: val for k, val in batch if keys[k] not in self.records}
            if new:
                if self.llm is None:
                    raise ValueError("Missing V1 block")
                replies = generate(self.llm, self.info, "v1", [q for uid, q in new.values()], self.mode)
                block = {ref: dict(**q, id=uid, batch=self.index,
                         **{k: r[k] for k in ("output", "finish", "tokens", "prompt_tokens")})
                         for (ref, (uid, q)), r in zip(new.items(), replies, strict=True)}
                v2.save(self.path/f"{self.index:04d}.json.gz", block)
                self.index += 1
                self.records.update(block)
            for k, ref in keys.items():
                r = self.records[ref]
                if not (0 <= r["tokens"] <= 4096 and r["prompt_tokens"] > 0
                        and r["finish"] in ("stop", "length")):
                    raise ValueError("Invalid V1 reply")
                self.used.add(ref)
                out[k] = (ref, r)
        return out


def v1_groups(docs, n):
    groups = {i-i%4: list(range(i-i%4, min(i-i%4+4, n))) for i in docs}
    if set(docs) != {i for group in groups.values() for i in group}:
        raise ValueError("V1 requires full original four-document groups (last group has three)")
    return groups


def run_team(base, info, path, indices, views, cache, forms, mode):
    import fcntl
    folder = base/"v1"
    folder.mkdir(exist_ok=True, parents=True)
    loc = folder/"groups"/f"{indices[0]:03d}"
    with (folder/f"{indices[0]:03d}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selected = [views[i] for i in indices]
        journal = Ledger(loc, path, info, "v1", mode)
        rows = team.execute(selected, cache, forms, journal.team_batch)
        if journal.used != set(journal.records):
            raise ValueError("Orphan V1 replies")
        for idx, row in zip(indices, rows, strict=True):
            # Materialize a read-only document view for independent replay.
            raw = folder/"raw"/f"{idx:03d}"
            records = {k: r for k, r in journal.records.items() if r["id"] == row["id"]}
            for j, b in enumerate(sorted({r["batch"] for r in records.values()})):
                v2.save(raw/f"{j:04d}.json.gz", {k: dict(r, batch=j)
                        for k, r in records.items() if r["batch"] == b})
            replay = Ledger(raw, None, info, "v1")
            check = execute(base, info["model"], "v1", idx, views[idx], cache, forms, replay, None)
            if row != check:
                raise ValueError("V1 single-document replay mismatch")
            v2.save(folder/"rows"/f"{idx:03d}.json", row)
        print("v1", indices, "calls", len(journal.records), flush=True)


def execute(base, name, stream, idx, view, cache, forms, ledger, source):
    def get(ref):
        return v2.read(v2.PARENT/name/"raw"/(ref+".json"))
    if stream == "v1":
        row, = team.execute([view], cache, forms, ledger.team_batch)
    elif stream == "v2":
        row = v2.p.execute(view, cache, forms, get, ledger.batch)
    elif stream == "v3":
        row = v3.study.execute(view, cache, get, ledger.batch, pool="pool")
    elif stream == "v3-bio":
        parent = v3.SERIES["pool"]/name if source == "frozen" else base/"v3"
        prev, raw = v3.run_one(parent, name, idx, view, cache, "pool")
        refs, grids = v3.study.prepare(view, cache, raw.__getitem__)
        if grids is None or refs != prev["seeds"]:
            raise ValueError("Unmatched input drafts")
        row, _ = bio.paired(view, grids["pool"], prev, raw, ledger.batch)
        row["source_row"] = v2.raw_hash(parent/"rows"/f"{idx:03d}.json")
        if row["calls"] != len(ledger.records):
            raise ValueError("Missing or orphan editor replies")
    elif stream == "v6":
        row = bank.collect(view, ledger.batch)
    else:
        raise ValueError(stream)
    if stream in ("v2", "v3"):
        parent = v2.read(v2.PARENT/name/"rows"/f"{idx:03d}.json")
        if row["seeds"] != parent["refs"]["full"][:len(row["seeds"])] or parent["id"] != view["id"]:
            raise ValueError("Upstream drafts differ")
    if row["id"] != view["id"] or ledger.used != set(ledger.records):
        raise ValueError("Document or replay mismatch")
    return row


def run_doc(base, info, path, stream, idx, view, cache, forms, source, mode):
    import fcntl
    folder = base/stream
    folder.mkdir(exist_ok=True, parents=True)
    loc = folder/"raw"/f"{idx:03d}"
    out = folder/"rows"/f"{idx:03d}.json"
    start = time.monotonic()
    with (folder/f"{idx:03d}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Ledger(loc, None if out.exists() else path, info, stream, mode)
        args = base, info["model"], stream, idx, view, cache, forms
        row = execute(*args, ledger, source)
        if row != execute(*args, Ledger(loc, None, info, stream), source):
            raise ValueError("Independent replay mismatch")
        v2.save(out, row)
    print(stream, idx, "calls", len(ledger.records), "seconds", round(time.monotonic()-start, 3), flush=True)


def run(a):
    if not __debug__ or not a.run.isalnum() or not 1 <= a.jobs <= 32:
        raise ValueError("Enable assertions, choose an alphanumeric run ID and 1–32 workers")
    streams, docs = a.versions, a.docs
    if len(set(streams)) != len(streams) or len(set(docs)) != len(docs) or not set(docs) <= set(range(79)):
        raise ValueError("Require unique train indices and versions")
    info = rpc(a.socket)
    if info["model"] != a.model or a.mode == "legacy" and (a.jobs != 1 or not info["bench"]):
        raise ValueError("Wrong model or incompatible benchmark mode")
    parent = v2.check_parent(a.model)
    if parent["manifest"] != info["manifest"]:
        raise ValueError("Model weights changed")
    views, cache = v2.get_inputs()
    forms = v2.morphology() if {"v1", "v2"} & set(streams) else None
    groups = v1_groups(docs, len(views)) if "v1" in streams else {}
    if groups:
        team.skills()
    base = ROOT/a.model/a.run
    if "v3-bio" in streams:
        folder = v3.SERIES["pool"]/a.model if a.id_source == "frozen" else base/"v3"
        if a.id_source == "frozen" or "v3" not in streams:
            for i in docs:
                if not (folder/"rows"/f"{i:03d}.json").exists():
                    raise ValueError(f"V3-BIO needs a finished ID document {i}")
    base.mkdir(exist_ok=True, parents=True)
    import fcntl
    with (base/"meta.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Server code is identified by the owner at startup. Its launcher is
        # never imported by the client and may have moved on disk since then.
        v2.save(base/"protocol.json", dict(server=info, id_source=a.id_source, mode=a.mode,
                inputs=parent["inputs"], parent=v2.raw_hash(v2.PARENT/a.model/"protocol.json"),
                sources={str(p): v2.raw_hash(p) for d in ("term_v2", "term_v3", "term_v3_bio", "term_v6",
                         "term_shared") for p in (Path("experiments")/d).glob("*.py")
                         if d != "term_shared" or p.name in ("__init__.py", "hub.py", "run.py")}))
    paired = a.id_source == "current" and "v3" in streams and "v3-bio" in streams

    def task(item):
        version, idx = item
        if version == "v1":
            return run_team(base, info, a.socket, groups[idx], views, cache, forms, a.mode)
        versions = ("v3", "v3-bio") if paired and version == "v3" else (version,)
        for s in versions:
            run_doc(base, info, a.socket, s, idx, views[idx], cache, forms, a.id_source, a.mode)

    schedule = [(s, i) for i in docs for s in streams if not (paired and s == "v3-bio")
                and (s != "v1" or i in groups)]
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(task, schedule))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--model", choices=v2.MODELS5, required=True)
    p.add_argument("--versions", nargs="+", choices=VERSIONS, required=True)
    p.add_argument("--docs", nargs="+", type=int, required=True)
    p.add_argument("--id-source", choices=("current", "frozen"), default="current")
    p.add_argument("--run", required=True)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--mode", choices=("legacy", "shared"), default="shared")
    run(p.parse_args())
