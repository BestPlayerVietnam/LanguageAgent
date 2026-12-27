"""Re-read raw files, reproduce checks and emit aggregates without document texts."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from statistics import median

from . import bench, paired, run
from .hub import digest

v2 = run.v2


def raw(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def check_trace(jobs, replies):
    if jobs.keys() != replies.keys():
        raise ValueError("Missing or unexpected stream")
    for key, docs in jobs.items():
        if sum(map(len, docs)) != len(replies[key]):
            raise ValueError("Incomplete trace")
    flat = [row for group in replies.values() for row in group]
    if any(row["finish"] not in ("stop", "length") or not row["prompt_tokens"] for row in flat):
        raise ValueError("Invalid completion")
    return dict(calls=len(flat), prompt=sum(x["prompt_tokens"] for x in flat),
                generated=sum(x["tokens"] for x in flat), cached=sum(x["cached"] for x in flat),
                lengths=sum(x["finish"]=="length" for x in flat))


def replay(name, tag, reference=None):
    base = bench.BASE/name/tag
    manifest, summary = [v2.read(base/(p+".json")) for p in ("manifest", "summary")]
    if not manifest.items() <= summary.items() or manifest["info"]["model"] != name:
        raise ValueError("Run identity mismatch")
    views, cache = v2.get_inputs()
    jobs = raw(base/"queries.json.gz")
    if (digest(jobs) != manifest["queries"] or jobs != bench.workload(name, views, cache)
            or manifest["counts"] != {k: sum(map(len, v)) for k, v in jobs.items()}):
        raise ValueError("Prompt reconstruction mismatch")
    first = raw(base/"0-legacy.json.gz")
    if reference is None:
        reference = (manifest["queries"], first)
    if reference[0] != manifest["queries"]:
        raise ValueError("Protocols have different prompts")
    checks, data, exact = {}, [], True
    for i in range(manifest["rounds"]):
        for mode in (("shared", "legacy") if i%2 else ("legacy", "shared")):
            key = f"{i}-{mode}"
            answers = raw(base/(key+".json.gz"))
            rec = v2.read(base/(key+".json"))
            changed = bench.contrast(first, answers)
            expected = dict(**check_trace(jobs, answers), mode=mode, round=i,
                            scores=bench.evaluate(views, jobs, answers), vs_first=changed)
            if (not expected.items() <= rec.items() or rec["seconds"] <= 0
                    or rec["rps"] != expected["calls"]/rec["seconds"]):
                raise ValueError("Quality or usage changed")
            exact &= not any(any(d.values()) for d in changed.values())
            data.append(rec)
            checks[key] = dict(raw_sha256=v2.raw_hash(base/(key+".json.gz")),
                               vs_reference=bench.contrast(reference[1], answers))
    times = {m: median(r["seconds"] for r in data if r["mode"] == m) for m in ("legacy", "shared")}
    if (data != summary["passes"] or times != summary["medians"] or exact != summary["exact"]
            or summary["speedup"] != times["legacy"]/times["shared"]):
        raise ValueError("Summary drift")
    return summary | {"checks": checks, "summary_sha256": v2.raw_hash(base/"summary.json")}, reference


def full(name, tag):
    base = run.ROOT/name
    plan, summary = [v2.read(base/tag/(p+".json")) for p in ("plan", "summary")]
    if not plan.items() <= summary.items():
        raise ValueError("Research plan mismatch")
    views, cache = v2.get_inputs()
    forms = v2.morphology()
    paths = [base/(tag+m) for m in ("legacy", "shared")]
    receipts = {}
    clients = []
    for folder in paths:
        protocol = v2.read(folder/"protocol.json")
        if protocol["server"] != plan["server"]:
            raise ValueError("Unexpected server")
        clients.append(protocol)
        for version in plan["versions"]:
            for i in plan["docs"]:
                loc = folder/version/"raw"/f"{i:03d}"
                ledger = run.Ledger(loc, None, protocol["server"], version)
                row = run.execute(folder, name, version, i, views[i], cache, forms, ledger,
                                  protocol["id_source"])
                if row != v2.read(folder/version/"rows"/f"{i:03d}.json"):
                    raise ValueError("Trajectory replay failed")
                receipts[f"{folder.name}/{version}/{i}"] = digest(ledger.records)
    a, b = clients
    drift = sorted(k for k in set(a["sources"]) | set(b["sources"])
                   if a["sources"].get(k) != b["sources"].get(k))
    if (set(drift) - {"experiments/term_shared/serve.py"} or
            {k for k in a if a[k] != b[k]} - {"mode", "sources"}):
        raise ValueError("Client code or upstream protocol drift")
    checks = paired.compare(*paths, plan["versions"], plan["docs"])
    for i, t in enumerate(summary["timings"]):
        if (t != v2.read(base/tag/(t["mode"]+".json"))
                or t["calls"] != sum(s["calls"][i] for s in checks.values())):
            raise ValueError("Timing or usage changed")
    exact = all(not (q["changed_docs"] or q["changed_decisions"]) for q in checks.values())
    if (summary["quality"] != checks or exact != summary["exact"] or
            summary["speedup"] != summary["timings"][0]["seconds"]/summary["timings"][1]["seconds"]):
        raise ValueError("Paired replay drift")
    return summary | {"checks": receipts, "summary_sha256": v2.raw_hash(base/tag/"summary.json"),
                      "disk_changes": drift, "loaded_server": plan["server"]["code"]}


def audit(name, runs, pairs):
    reference, traces = None, {}
    for tag in runs:
        record, baseline = replay(name, tag, reference)
        if reference is None:
            reference = baseline
        traces[tag] = record
    return dict(model=name, trace=traces, paired={tag: full(name, tag) for tag in pairs})


def compact(report):
    """Portable numerical record. Keep text, identifiers and predictions on the research hosts."""
    data = dict(model=report["model"], reference_trace=next(iter(report["trace"]), None),
                trace={}, paired={})
    for tag, trace in report["trace"].items():
        spec = trace["info"]
        counts = trace["counts"]
        result = {k: trace[k] for k in ("summary_sha256", "queries", "counts", "medians", "speedup", "exact")}
        result.update(policy=spec.get("policy", "dynamic"), profile=spec["profile"],
                      devices=spec["devices"], packages=spec["packages"], passes=[])
        for item in trace["passes"]:
            key = str(item["round"])+"-"+item["mode"]
            ref = trace["checks"][key]
            row = {k: item[k] for k in ("mode", "round", "seconds", "calls", "prompt", "generated",
                                       "cached", "lengths", "mixed_steps")}
            row["raw_sha256"] = ref["raw_sha256"]
            row["micro_F1"] = {k: v["micro"] for k, v in item["scores"].items()}
            for label, changes in (("vs_own_first", item["vs_first"]), ("vs_reference", ref["vs_reference"])):
                row[label] = {k: changes[k]["tokens"] for k in counts}
                row[label+"_text_changes"] = sum(x["text"] for x in changes.values())
                row[label+"_finish_changes"] = sum(x["finish"] for x in changes.values())
            result["passes"].append(row)
        data["trace"][tag] = result
    for tag, pair in report["paired"].items():
        data["paired"][tag] = {k: pair[k] for k in ("summary_sha256", "timings", "speedup", "exact",
                                                    "jobs", "versions", "quality", "disk_changes", "loaded_server")}
    return data


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=v2.MODELS5)
    p.add_argument("--traces", nargs="*", default=[])
    p.add_argument("--pairs", nargs="*", default=[])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--compact", action="store_true")
    a = p.parse_args()
    if not __debug__ or not (a.traces or a.pairs) or any(not t.isalnum() for t in a.traces+a.pairs):
        p.error("Expected one or more run identifiers and enabled assertions")
    result = audit(a.model, a.traces, a.pairs)
    v2.save(a.output, compact(result) if a.compact else result)
    print("verified", a.output, v2.raw_hash(a.output))
