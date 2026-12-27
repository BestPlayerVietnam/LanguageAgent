"""Recount frozen train-only predictions from raw strings and the corpus archive."""

import argparse
import csv
import io
import json
import os
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

from experiments.replication import ARMS, ROOT, SEEDS, run
from experiments.roles.transport import require
from languageagent.corpus import SHA, read, split
from languageagent.evidence import fingerprint
from languageagent.term_experiment import locked_json

METHODS = (*ARMS[2:], "vote_direct")
LABELS = (
    "tp",
    "fp",
    "fn",
    "failure",
    "empty",
    "i_start",
    "i_hit",
    "calls",
    "input_tokens",
    "output_tokens",
)
MODELS = ("gemma4", "qwen9", "gemma12", "llama70", "qwen72")


def decode(raw, n):
    # Independent of the execution decoder. Use a full string and the fixed input length.
    try:
        text = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if type(text) is not str:
        return None
    seq = text.split(" ")
    if len(seq) != 2 * n or seq[::2] != list(map(str, range(1, n + 1))):
        return None
    if any(t not in ("B", "O", "I") for t in seq[1::2]) or seq[1] == "I":
        return None
    labels = "".join(seq[1::2])
    return {m.span(): labels[m.start()] for m in re.finditer("[BI]I*", labels)}


def archive_gold():
    data = ROOT / "data"
    raw = data / "ruserrc_v2.zip"
    require(sha256(raw.read_bytes()).hexdigest() == SHA, "Corpus archive changed")
    docs = split(data, "train", "ner")[56:79]
    gold = {}
    with ZipFile(raw) as z:
        for d in docs:
            uid = d["id"]
            rows = list(
                csv.DictReader(
                    io.StringIO(
                        z.read("ruserrc_v2/texts/" + uid + ".csv").decode("utf-8-sig")
                    )
                )
            )
            require(
                [r["token"] for r in rows] == d["tokens"]
                and all(r["id"] == str(i) for i, r in enumerate(rows)),
                "Wrong original tokens",
            )
            tags = ["O"] * len(rows)
            for a, b in d["terms"]:
                require(
                    0 <= a < b <= len(rows) and tags[a:b] == ["O"] * (b - a),
                    "Overlapping gold",
                )
                tags[a:b] = ["B-TERM"] + ["I-TERM"] * (b - a - 1)
            require([r["tag"] for r in rows] == tags, "Changed gold tags")
            gold[uid] = set(map(tuple, d["terms"]))
    require(len(gold) == 23, "Wrong document set")
    return gold, {d["id"]: len(d["tokens"]) for d in docs}


def intersection_vote(parts):
    # For three distinct ballots, majority is exactly the union of the three intersections.
    require(len(parts) == 3, "Wrong number of ballots")
    a, b, c = map(set, parts)
    return (a & b) | (a & c) | (b & c)


def count(gold, events, vote):
    valid = all(item["spans"] is not None for item in events)
    starts = set()
    if not valid:
        out = set()
    elif vote:
        out = intersection_vote([item["spans"] for item in events])
    else:
        spans = events[-1]["spans"]
        out = set(spans)
        starts = {s for s, t in spans.items() if t == "I"}
    v = [
        len(out & gold),
        len(out - gold),
        len(gold - out),
        int(not valid),
        int(valid and not out),
        len(starts),
        len(starts & gold),
        len(events),
        sum(e["input"] for e in events),
        sum(e["output"] for e in events),
    ]
    return (out if valid else None), v


def micro(sums):
    tp, fp, fn = np.moveaxis(sums[..., :3], -1, 0)
    den = 2 * tp + fp + fn
    require(np.all(den > 0), "Undefined F1 in resampling")
    return 200.0 * tp / den


def vectors(data, weights):
    # Each document draw applies jointly to every arm, model and execution seed.
    require(
        data.ndim == 3
        and len(weights.shape) == 2
        and data.shape[1] == weights.shape[1],
        "Wrong document axis",
    )
    return micro(weights @ data[:, :, :3])


def recount(folder):
    gold, lengths = archive_gold()
    matrix = {}
    direct = {}
    ids = set()
    totals = {}
    evidence = {}
    reference = None
    strict = Counter()
    for seed in SEEDS:
        root = folder / f"s{seed}"
        p = read(root / "protocol.json")
        done = read(root / "complete.json")
        rows = read(root / "predictions.json")
        require(
            p["mode"] in ("paid", "local")
            and p["no_holdout"]
            and p["seed"] == seed
            and p["range"] == [56, 79]
            and tuple(p["settings"]["targets"]) == MODELS,
            "Wrong run",
        )
        require(
            done["status"] == "train_predictions"
            and done["rows"] == fingerprint(rows)
            and done["protocol"] == fingerprint(p),
            "Rows changed",
        )
        fixed = {
            k: p[k]
            for k in (
                "inputs",
                "hints",
                "routes",
                "programs_from",
                "plans",
                "source",
                "mode",
            )
        }
        if evidence:
            require(fixed == reference, "Not the same frozen study")
        else:
            reference = fixed
        evidence[str(seed)] = fingerprint(done)
        events = {}
        for filename, digest in done["events"].items():
            file = root / "events" / filename
            require(
                sha256(file.read_bytes()).hexdigest() == digest, "Changed receipt file"
            )
            rec = read(file)
            response = rec["response"]
            e = rec["event"]
            model = file.parent.name
            require(
                fingerprint(e) == file.stem
                and fingerprint(rec["body"]) == rec["request_sha256"] == e["input"]
                and fingerprint(response) == rec["receipt"],
                "Changed request or response",
            )
            require(
                rec["body"]["seed"] == e["seed"] == seed
                and rec["body"]["temperature"] == 0
                and response["model"]
                == rec["body"]["model"]
                == p["routes"][model]["model"]
                and response["finish_reason"] == "stop",
                "Generation mismatch",
            )
            if p["mode"] == "paid":
                require(
                    response["id"]
                    and response["id"] not in ids
                    and response["provider"].lower() == "deepinfra",
                    "Duplicated or rerouted",
                )
                ids.add(response["id"])
            spans = decode(response["raw"], lengths[e["uid"]])
            strict[model, "valid" if spans is not None else "invalid"] += 1
            usage = response["tokens"]
            events[model, file.stem] = {
                "spans": spans,
                "input": usage["prompt_tokens"],
                "output": usage["completion_tokens"],
                "uid": e["uid"],
                "slot": e["slot"],
            }
        markers = list(root.glob("timeouts-*/*.json"))
        for f in markers:
            k = f.name.split("-")[0]
            marker = read(f)
            item = read(root / "events" / k / (fingerprint(marker["event"]) + ".json"))
            require(
                marker["event"] == item["event"]
                and marker["request_sha256"] == item["request_sha256"],
                "Different resend",
            )
        totals[str(seed)] = {
            "actual": len(events),
            "logical": done["logical"],
            "recoveries": len(markers),
            "rows": len(rows),
        }
        expected = {
            (k, u, a)
            for k in MODELS
            for u in gold
            for a in (ARMS if seed == 42 else ARMS[2:])
        }
        lookup = {(r["model"], r["uid"], r["arm"]): r["events"] for r in rows}
        for row in rows:
            k, u, a = row["model"], row["uid"], row["arm"]
            expected.remove((k, u, a))
            trace = [events[k, f] for f in row["events"]]
            require(
                trace
                and all(v["uid"] == u for v in trace)
                and len(set(row["events"])) == len(trace),
                "Unexpected trace",
            )
            if a.startswith("vote_"):
                graph = a.removeprefix("vote_")
                require(
                    row["events"] == lookup[k, u, "direct"] + lookup[k, u, graph][:2],
                    "Different ballots",
                )
            if a == "cascade":
                require(
                    row["events"][0] == lookup[k, u, "specialists"][0],
                    "Unpaired first response",
                )
            if a == "fixed" and p["plans"][k]["fixed"] == p["plans"][k]["ours"]:
                require(
                    row["events"] == lookup[k, u, "ours"],
                    "Identical branches re-sampled",
                )
            if a == "direct":
                direct[k, u, seed] = trace[0]
            result, counts = count(gold[u], trace, a.startswith("vote_"))
            require(
                (row["prediction"] is None and result is None)
                or (
                    result is not None
                    and row["prediction"] == [list(x) for x in sorted(result)]
                ),
                "Different boundaries",
            )
            matrix[k, a, seed, u] = counts
        require(not expected, "Missing predictions")
    for k in MODELS:
        for u, g in gold.items():
            _, counts = count(g, [direct[k, u, t] for t in SEEDS], True)
            matrix[k, "vote_direct", 0, u] = counts
    meta = {
        "evidence": evidence,
        "seeds": totals,
        "tokens": sum(lengths.values()),
        "gold": sum(map(len, gold.values())),
        "formats": {k: {a: strict[k, a] for a in ("valid", "invalid")} for k in MODELS},
        "same_plans": {
            k: reference["plans"][k]["fixed"] == reference["plans"][k]["ours"]
            for k in MODELS
        },
    }
    return matrix, tuple(gold), meta


def pairs():
    for k in MODELS:
        for a, b in (
            ("ours", "direct"),
            ("ours", "fixed"),
            ("specialists", "replicas"),
            ("cascade", "specialists"),
            ("vote_specialists", "specialists"),
            ("vote_replicas", "replicas"),
            ("vote_specialists", "vote_replicas"),
            ("vote_direct", "direct"),
        ):
            yield k, a, k, b, False
        for a in (
            "replicas",
            "specialists",
            "cascade",
            "fixed",
            "vote_specialists",
            "vote_replicas",
        ):
            yield k, a, k, "direct", False
        for a in (
            "vote_specialists",
            "vote_replicas",
            "ours",
            "specialists",
            "cascade",
        ):
            yield k, a, k, "vote_direct", False
        for b in ("ouroboros", "llm"):
            yield k, "ours", k, b, True
    for k in MODELS[:3]:
        for big in MODELS[3:]:
            yield k, "ours", big, "direct", False
            yield k, "ours", big, "llm", True


def summary(matrix, docs):
    n = len(docs)
    rng = np.random.default_rng(42)
    draws = rng.integers(n, size=(10000, n))
    weights = np.vstack(
        (
            np.ones((1, n), int),
            1 - np.eye(n, dtype=int),
            np.array([np.bincount(r, minlength=n) for r in draws]),
        )
    )
    stats = {}
    tables = []
    document_counts = []
    for k in MODELS:
        for a in (*ARMS, "vote_direct"):
            seeds = (
                (0,)
                if a == "vote_direct"
                else (42,)
                if a in ("llm", "ouroboros")
                else SEEDS
            )
            array = np.array(
                [[matrix[k, a, t, u] for u in docs] for t in seeds], dtype=np.int64
            )
            stat = vectors(array, weights)
            stats[k, a] = stat
            for i, t in enumerate(seeds):
                for u, values in zip(docs, array[i].tolist(), strict=True):
                    document_counts.append(
                        {
                            "model": k,
                            "arm": a,
                            "seed": t,
                            "uid": u,
                            **dict(zip(LABELS, values, strict=True)),
                        }
                    )
                tables.append(
                    {
                        "model": k,
                        "arm": a,
                        "seed": t,
                        "micro_f1": float(stat[i, 0]),
                        **dict(zip(LABELS, array[i].sum(axis=0).tolist(), strict=True)),
                    }
                )
    comparisons = []
    for k, a, h, b, single in pairs():
        left, right = stats[k, a], stats[h, b]
        delta = left[:1] - right[:1] if single else left - right
        differences = delta.mean(axis=0)
        lo, hi = np.percentile(differences[1 + n :], [2.5, 97.5])
        comparisons.append(
            {
                "model": k,
                "arm": a,
                "reference_model": h,
                "reference": b,
                "execution": "42" if single else "all",
                "delta": float(differences[0]),
                "lo": float(lo),
                "hi": float(hi),
                "loo_min": float(differences[1 : 1 + n].min()),
                "loo_max": float(differences[1 : 1 + n].max()),
                "per_seed": [float(x) for x in delta[:, 0]]
                if len(left) == len(right)
                else [],
            }
        )
    aggregated = [
        {"model": k, "arm": a, "mean_micro_f1": mean(map(float, s[:, 0]))}
        for (k, a), s in stats.items()
    ]
    return {
        "comparisons": comparisons,
        "means": aggregated,
        "seeds": tables,
        "documents": document_counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for seed in SEEDS:
        target = args.folder / f"s{seed}"
        mode = read(target / "protocol.json")["mode"]
        require(mode in ("local", "paid"), "No fixture metrics")
        run(
            args.parent,
            target,
            Path(os.environ["LANGUAGEAGENT_KLAN"]),
            mode,
            seed,
            readonly=True,
        )
    matrix, docs, meta = recount(args.folder)
    report = summary(matrix, docs)
    locked_json(args.folder / "recount.json", {"meta": meta, **report})
    print("Recount", meta, flush=True)
