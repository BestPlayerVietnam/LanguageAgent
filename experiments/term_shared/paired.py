"""End-to-end check of full harness paths. Never mix new rows into frozen studies."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
import time

from . import run
from .hub import rpc, VERSIONS, digest

v2 = run.v2


def compare(first, other, streams, docs):
    from languageagent.corpus import split
    labels = split(Path("data"), "train", "ner")
    views, _ = v2.get_inputs()
    result = {}
    for stream in streams:
        totals = dict(calls=[0, 0], unmatched=[0, 0], changed=0, changed_docs=0,
                      changed_decisions=0, changed_spans=0, failures=[0, 0])
        arms = {}
        for i in docs:
            view = views[i]
            if any(view[k] != labels[i][k] for k in view):
                raise ValueError("Train document mismatch")
            gold = set(map(tuple, labels[i]["terms"]))
            rows, raw = [], []
            for side, base in enumerate((first, other)):
                row = v2.read(base/stream/"rows"/f"{i:03d}.json")
                if row["id"] != view["id"]:
                    raise ValueError("Document order mismatch")
                rows.append(row)
                raw.append(v2.Ledger(base/stream/"raw"/f"{i:03d}").records)
                totals["calls"][side] += len(raw[side])
                totals["failures"][side] += len(row.get("failed", {}))
            keys = [set(d) for d in raw]
            for side in range(2):
                totals["unmatched"][side] += len(keys[side]-keys[1-side])
            changed = 0
            for key in keys[0] & keys[1]:
                a, b = [rs[key] for rs in raw]
                if any(a[k] != b[k] for k in ("messages", "prompt_tokens", "id")):
                    raise ValueError("Address collision")
                changed += any(a[k] != b[k] for k in ("output", "finish", "tokens"))
            totals["changed"] += changed
            totals["changed_docs"] += int(bool(changed or keys[0] != keys[1]))
            if stream == "v6":
                for left, right in zip(rows[0]["table"], rows[1]["table"], strict=True):
                    totals["changed_decisions"] += sum(a[0]!=b[0] for a,b in zip(left, right, strict=True))
                continue
            names = [set(r["pred"]) | set(r["failed"]) for r in rows]
            if names[0] != names[1]:
                raise ValueError("Incomplete arms")
            for arm in sorted(names[0]):
                entries = arms.setdefault(arm, [dict(tp=0, pred=0, gold=0) for _ in range(2)])
                pair = [set(map(tuple, row["pred"].get(arm, []))) for row in rows]
                totals["changed_spans"] += len(pair[0] ^ pair[1])
                totals["changed_decisions"] += int(pair[0] != pair[1] or
                                      rows[0]["failed"].get(arm) != rows[1]["failed"].get(arm))
                for rec, spans in zip(entries, pair):
                    rec["tp"] += len(gold & spans)
                    rec["pred"] += len(spans)
                    rec["gold"] += len(gold)
        for entries in arms.values():
            for rec in entries:
                denom = rec["pred"]+rec["gold"]
                rec["micro"] = 2*rec["tp"]/denom if denom else None
        result[stream] = dict(**totals, arms=arms)
    return result


def paired(a):
    info = rpc(a.socket)
    if not info["bench"] or not a.run.isalnum():
        raise ValueError("Isolated --bench socket and unique alphanumeric run required")
    base = run.ROOT/info["model"]
    dest = base/a.run
    paths = [base/(a.run+m) for m in ["legacy", "shared"]]
    if any(f.exists() for f in paths):
        raise FileExistsError("Never time a resumed run")
    dest.mkdir(parents=True, exist_ok=False)
    spec = dict(server=info, docs=a.docs, versions=a.versions, jobs=a.jobs, script=v2.raw_hash(Path(__file__)))
    v2.save(dest/"plan.json", spec)
    timings = []
    for mode, folder in zip(("legacy", "shared"), paths):
        rpc(a.socket, "reset", server=digest(info))
        prev = rpc(a.socket, "stats")
        start = time.monotonic()
        run.run(Namespace(model=info["model"], socket=a.socket, mode=mode, run=folder.name,
                          docs=a.docs, jobs=a.jobs if mode=="shared" else 1,
                          id_source=a.id_source, versions=a.versions))
        after = rpc(a.socket, "stats")
        timings.append(dict(mode=mode, seconds=time.monotonic()-start,
                            calls=after["finished"]-prev["finished"],
                            mixed_steps=after["mixed_steps"]-prev["mixed_steps"]))
        print(timings[-1], flush=True)
        v2.save(dest/(mode+".json"), timings[-1])
    quality = compare(*paths, a.versions, a.docs)
    for i, t in enumerate(timings):
        if t["calls"] != sum(s["calls"][i] for s in quality.values()):
            raise ValueError("Unaccounted model traffic")
    summary = dict(**spec, timings=timings, quality=quality, speedup=timings[0]["seconds"]/timings[1]["seconds"],
                   exact=all(not (q["changed_docs"] or q["changed_decisions"]) for q in quality.values()))
    v2.save(dest/"summary.json", summary)
    print("summary", summary["speedup"], "exact", summary["exact"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--docs", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--versions", choices=VERSIONS, nargs="+", default=["v2", "v6"])
    p.add_argument("--id-source", choices=("current", "frozen"), default="current")
    p.add_argument("--jobs", type=int, default=6)
    paired(p.parse_args())
