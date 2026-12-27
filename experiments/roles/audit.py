"""Verify provenance and recount all document-level effects, including shared outputs."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from languageagent.corpus import digest, read, save
from languageagent.evidence import fingerprint
from languageagent.task import public
from languageagent.term_audit import seal

from .program import arms, bindings, unpack_answer
from .transport import check_response, require


def verify_decisions(row, view, events, protocol, model):
    calls = row["decisions"]
    cfg = row["program"]
    graph = cfg["shape"] not in ("index", "raw_index", "mark", "catalog")
    require(len(calls) == (3 if graph else 1), "Missing decisions")
    for step in calls:
        event = events[step["event"]]
        req = event["event"]
        require(
            req["phase"] == "application"
            and req["uid"] == view["id"]
            and req["arm"] == row.get("reused_from", row["arm"])
            and req["slot"] == step["slot"]
            and step["kind"] == req["kind"],
            "Bad invocation reference",
        )
        require(event["response"]["raw"] == step["raw"], "Replaced response")
        expected = {
            n: protocol["skills"][n] for n in bindings(step["role"], cfg["pack"])
        }
        require(step["skills"] == expected, "Wrong skill binding")
        if graph and cfg["shape"] != "single":
            env = step["envelope"]
            require(
                env["lineage"]["parent_task_id"] == step["parent"]
                and env["task_id"] == step["task"]
                and env["model"] == model
                and env["effective_executor"] == "native"
                and env["tool_profile"] == "local_readonly_subagent",
                "Incorrect delegation",
            )
        output, invalid = unpack_answer(
            step["raw"], step["kind"], view, step["candidates"] or []
        )
        require(
            output == list(map(tuple, step["output"])) and invalid == step["invalid"],
            "Parsed output changed",
        )
    if graph:
        pool = set(map(tuple, row["klan"]["phrases"]))
        for step in calls[:2]:
            pool.update(map(tuple, step["output"]))
        require(
            sorted(pool) == list(map(tuple, calls[-1]["candidates"])),
            "Missing or invented candidates",
        )
    require(
        output == list(map(tuple, row["output"])) and invalid == row["invalid"],
        "Wrong final answer",
    )
    return output, invalid


def inspect(root, attempt, p, lock, docs):
    keys = p["settings"]["models"]
    require(
        lock["protocol"] == fingerprint(p) and set(lock["locked"]) == set(keys),
        "Invalid global lock",
    )
    require(
        read(root / "application.started") == {"frozen": fingerprint(lock)},
        "Broken lock linkage",
    )
    require(not list(root.glob("events/*/pending/*.json")), "Unconfirmed requests")
    require(
        p["no_holdout"] and list(docs) == p["splits"]["application"],
        "Incorrect population",
    )
    seen = set()
    for group in p["splits"].values():
        require(not set(group) & seen and len(group) == len(set(group)), "Leakage")
        seen.update(group)
    records = []
    identifiers = set()
    counts = Counter()
    for k in keys:
        frozen = lock["locked"][k]
        model = p["routes"][k]["model"]
        search = root / lock["attempt"] / k / "search"
        require(
            read(search / "programs.json") == frozen["programs"], "Modified programs"
        )
        programs = arms(frozen["programs"])
        events = {}
        development = {}
        edits = Counter()
        for f in (root / "events" / k).glob("*.json"):
            e = read(f)
            check_response(e, p["mode"])
            ev = e["event"]
            require(
                e["body"]["model"] == model
                and fingerprint(ev) == f.stem
                and e["body"]["seed"] == p["settings"]["seed"],
                "Identity mismatch",
            )
            if p["mode"] == "paid":
                rid = e["response"]["id"]
                require(
                    rid not in identifiers
                    and e["body"]["provider"]["only"] == ["deepinfra"]
                    and e["body"]["provider"]["allow_fallbacks"] is False,
                    "Provider drift or duplicate",
                )
                identifiers.add(rid)
            if ev["phase"] == "edit":
                require(ev["uid"] == "edit", "Editor document")
                edits[ev["kind"]] += 1
            else:
                phase = "fit" if ev["phase"] == "graph_fit" else ev["phase"]
                require(ev["uid"] in p["splits"][phase], "Wrong stage")
            if ev["phase"] != "application":
                development[f.stem] = digest(f.read_bytes())
            events[f.stem] = e
        require(development == frozen["events"], "Modified search receipts")
        require(
            edits
            == Counter(
                reflect=p["settings"]["gepa_edits"],
                fixed=p["settings"]["aflow_edits"],
                ours=p["settings"]["aflow_edits"],
            ),
            "Unequal search",
        )
        for arm in ("fixed", "ours"):
            trace = read(search / (arm + ".json"))
            require(
                trace["best_round"]
                == max(trace["rounds"], key=lambda x: x["score"])["id"],
                "Invalid search selection",
            )
        expected = {(u, arm) for u in docs for arm in programs}
        unique = set()
        used = set()
        agg = {arm: Counter() for arm in programs}
        for row in read(attempt / k / "predictions.json"):
            uid, arm = row["id"], row["arm"]
            require(
                (uid, arm) in expected and row["program"] == programs[arm].__dict__,
                "Missing or changed arm",
            )
            expected.remove((uid, arm))
            if "reused_from" in row:
                src = row["reused_from"]
                require(
                    (uid, src) in unique and programs[arm] == programs[src],
                    "Incorrect reuse",
                )
                counts["reused"] += 1
            else:
                unique.add((uid, arm))
            doc = docs[uid]
            values, bad = verify_decisions(row, public(doc, "ner"), events, p, model)
            truth = Counter(map(tuple, doc["terms"]))
            hits = (truth & Counter(values)).total()
            nums = {
                "tp": hits,
                "fp": len(values) - hits + bad,
                "fn": truth.total() - hits,
            }
            require(
                all(row["score"][z] == n for z, n in nums.items()),
                "Inconsistent counters",
            )
            tally = agg[arm]
            tally.update(nums)
            tally["invalid"] += bad
            tally["documents"] += 1
            tally["klan"] += row["klan"] is not None
            for step in row["decisions"]:
                used.add(step["event"])
                tally["turns"] += 1
                tally["invalid_turns"] += step["invalid"] > 0
                tally["delegated"] += step["parent"] is not None
                tokens = events[step["event"]]["response"].get("tokens", {})
                tally["tokens"] += sum(tokens.values())
            counts["rescored"] += 1
        require(
            not expected and used == set(events) - set(development),
            "Incomplete application",
        )
        counts["events"] += len(events)
        counts["search"] += len(development)
        for arm, tally in agg.items():
            den = 2 * tally["tp"] + tally["fp"] + tally["fn"]
            records.append(
                {
                    "model": k,
                    "arm": arm,
                    "shape": programs[arm].shape,
                    "pack": programs[arm].pack,
                    "micro_f1": 2 * tally["tp"] / den if den else None,
                    **tally,
                }
            )
    return records, dict(counts)


def finalize(root, attempt, p, lock, docs):
    rows, audit = inspect(root, attempt, p, lock, docs)
    fixture = p["mode"] == "fixture"
    if not fixture:
        save(attempt / "scores.json", rows)
        with (attempt / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    save(attempt / "audit.json", audit)
    result = {
        "status": "fixture_only" if fixture else "train_calibration",
        "audit": audit,
        "directory": attempt.name,
        "frozen": fingerprint(lock),
        "files": seal(attempt),
        "events": seal(root / "events"),
        "search": seal(root / lock["attempt"]),
    }
    save(root / "complete.json", result)
    return result


def verify(root):
    from .run import partitions

    p = read(root / "protocol.json")
    lock = read(root / "frozen.json")
    result = read(root / "complete.json")
    folder = root / result["directory"]
    require(
        folder.resolve().parent == root.resolve()
        and (root / lock["attempt"]).resolve().parent == root.resolve(),
        "Bad path",
    )
    require(
        result["status"]
        == ("fixture_only" if p["mode"] == "fixture" else "train_calibration"),
        "Wrong result type",
    )
    require(
        result["frozen"] == fingerprint(lock)
        and seal(folder) == result["files"]
        and seal(root / "events") == result["events"]
        and seal(root / lock["attempt"]) == result["search"],
        "Damaged receipt",
    )
    split = partitions(p["settings"])
    require(
        {k: [d["id"] for d in docs] for k, docs in split.items()} == p["splits"],
        "Changed data",
    )
    docs = {d["id"]: d for d in split["application"]}
    rows, counts = inspect(root, folder, p, lock, docs)
    require(counts == result["audit"], "Audit changed")
    if p["mode"] != "fixture":
        require(read(folder / "scores.json") == rows, "Metrics mismatch")
    return {"status": result["status"], **counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root)))
