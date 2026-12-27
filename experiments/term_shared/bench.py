"""Fresh inference on a fixed train-only mix. Never feed archived outputs to the sampler."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from statistics import median
import time

from experiments import term_team as team
from experiments.term_v3 import study as study
from experiments.term_v3_bio import codec
from experiments.term_v6 import bank
from .hub import rpc, generate, digest

v2, v3 = bank.v2, bank.v3
BASE = v3.ROOT/"p12-shared"/"bench"
ARMS = ("direct", "rich")
N = 6


def editors(name, views, cache):
    # Reconstruct the first registered ID editor batch and its BIO counterparts.
    view = views[0]
    row, raw = v3.run_one(v3.SERIES["pool"]/name, name, 0, view, cache, "pool")
    seeds, grids = study.prepare(view, cache, raw.__getitem__)
    if seeds != row["seeds"]:
        raise ValueError("Parent drift")
    groups = grids["pool"]
    mem = study.memory.build(view["id"], groups)
    seen = set()
    for g, parent in zip(groups, row["groups"], strict=True):
        spans = tuple((s.lo, s.hi) for s in g)
        for j in range(len(g)):
            panel = study.Panel(spans, j)
            for (_, _, mode, _), q in study.variants(view, panel, mem, j == parent["pivot"]):
                key = study.digest([view["id"], q])
                if key not in seen:
                    seen.add(key)
                    if any(raw[key][k] != v for k, v in q.items()):
                        raise ValueError("ID prompt mismatch")
                    yield q, codec.convert(q, panel, mode)


def workload(name, views, cache):
    first = v2.Ledger(v2.SERIES/name/"raw"/"000")
    initial = [{k: r[k] for k in ("messages", "regex", "grammar") if k in r}
               for r in first.records.values() if r["batch"] == 0]
    ed = list(islice(editors(name, views, cache), v2.BATCH))
    return dict(v1=[[team.query(v, a, "single") for v in views[:N] for a in ARMS]],
                v2=[initial], v3=[[a for a, _ in ed]], **{"v3-bio": [[b for _, b in ed]]},
                v6=[[bank.query(v, side, i+1) for i in range(len(v["tokens"])) for side in (0, 1)]
                    for v in views[:3]])


def evaluate(views, jobs, replies):
    from languageagent.corpus import split
    docs = split(Path("data"), "train", "ner")
    scores = {}
    for j, arm in enumerate(ARMS):
        tp = gold = predicted = failed = 0
        spans = []
        for i, v in enumerate(views[:N]):
            if any(docs[i][k] != value for k, value in v.items()):
                raise ValueError("Train document mismatch")
            k = i*len(ARMS)+j
            rec = dict(**jobs["v1"][0][k], **replies["v1"][k], id=v["id"])
            try:
                labels = set(map(tuple, team.b.decode_tags(team.b.parse(rec, "tags"))))
            except ValueError as exc:
                if str(exc) != "format" and not str(exc).startswith("finish_"):
                    raise
                labels = set()
                failed += 1
            g = set(map(tuple, docs[i]["terms"]))
            tp += len(labels & g)
            gold += len(g)
            predicted += len(labels)
            spans.append(sorted(labels))
        scores[arm] = dict(tp=tp, gold=gold, predicted=predicted, failed=failed,
                           spans=digest(spans), micro=2*tp/(gold+predicted))
    for q, r in zip((q for doc in jobs["v6"] for q in doc), replies["v6"], strict=True):
        bank.parse(q, {**q, **r})
    return scores


def contrast(a, b):
    answer = {}
    for stream, rows in a.items():
        changes = dict(input=0, tokens=0, text=0, finish=0)
        for x, y in zip(rows, b[stream], strict=True):
            for field, attr in zip(changes, ("input_hash", "output_hash", "output", "finish")):
                changes[field] += x[attr] != y[attr]
        if changes["input"]:
            raise ValueError("Different tokenized inputs")
        answer[stream] = changes
    return answer


def measure(path, info, jobs, mode):
    def one(name):
        out = []
        for group in jobs[name]:
            for i in range(0, len(group), v2.BATCH):
                out.extend(generate(path, info, name, group[i:i+v2.BATCH], mode))
        return name, out
    rpc(path, "reset", server=digest(info))
    before = rpc(path, "stats")
    t = time.perf_counter()
    if mode == "legacy":
        outputs = dict(map(one, jobs))
    else:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            outputs = dict(pool.map(one, jobs))
    seconds = time.perf_counter()-t
    after = rpc(path, "stats")
    flat = [r for batch in outputs.values() for r in batch]
    if after["finished"]-before["finished"] != len(flat):
        raise ValueError("Unexpected concurrent traffic")
    mixed = after["mixed_steps"]-before["mixed_steps"]
    if mode == "shared" and info.get("policy", "dynamic") == "dynamic" and len(jobs) > 1 and not mixed:
        raise ValueError("No version overlap")
    if info.get("policy") == "intact" and mixed:
        raise ValueError("Unexpected overlap between intact batches")
    stats = dict(mode=mode, seconds=seconds, calls=len(flat), mixed_steps=mixed,
                 steps=after["steps"]-before["steps"], rps=len(flat)/seconds,
                 cached=sum(r["cached"] for r in flat), lengths=sum(r["finish"]=="length" for r in flat),
                 prompt=sum(r["prompt_tokens"] for r in flat), generated=sum(r["tokens"] for r in flat))
    return outputs, stats


def benchmark(path, tag, rounds):
    info = rpc(path)
    name = info["model"]
    if not info["bench"] or not tag.isalnum() or rounds < 1:
        raise ValueError("Need isolated bench socket, unique alphanumeric run and positive rounds")
    base = BASE/name/tag
    base.mkdir(exist_ok=False, parents=True)
    views, cache = v2.get_inputs()
    jobs = workload(name, views, cache)
    counts = {k: sum(map(len, v)) for k, v in jobs.items()}
    manifest = dict(info=info, queries=digest(jobs), train=[v["id"] for v in views[:N]],
                    counts=counts, rounds=rounds, script=v2.raw_hash(Path(__file__)))
    v2.save(base/"manifest.json", manifest)
    v2.save(base/"queries.json.gz", jobs)
    print("workload", counts, flush=True)
    # Touch both APIs and one example per stream before starting the clock.
    warmup = {k: [g[0][:1]] for k, g in jobs.items()}
    for mode in ("legacy", "shared"):
        print("warm", measure(path, info, warmup, mode)[1], flush=True)
    data, control = [], None
    for i in range(rounds):
        order = ["legacy", "shared"]
        if i % 2:
            order.reverse()
        for mode in order:
            answers, stats = measure(path, info, jobs, mode)
            v2.save(base/f"{i}-{mode}.json.gz", answers)
            if control is None:
                control = answers
            stats.update(round=i, scores=evaluate(views, jobs, answers), vs_first=contrast(control, answers))
            data.append(stats)
            v2.save(base/f"{i}-{mode}.json", stats)
            print("pass", i, mode, round(stats["seconds"], 3), stats["mixed_steps"],
                  sum(c["tokens"] for c in stats["vs_first"].values()), flush=True)
    seconds = {m: median(r["seconds"] for r in data if r["mode"] == m) for m in order}
    summary = dict(**manifest, passes=data, medians=seconds,
                   speedup=seconds["legacy"]/seconds["shared"],
                   exact=all(not any(d.values()) for r in data for d in r["vs_first"].values()))
    v2.save(base/"summary.json", summary)
    print("summary", seconds, summary["speedup"], "exact", summary["exact"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--rounds", type=int, default=2)
    a = p.parse_args()
    benchmark(a.socket, a.run, a.rounds)
