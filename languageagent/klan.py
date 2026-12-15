"""Batch stateless local KLAN analysis with reversible UTF-8/token offsets."""

import json
import os
import subprocess
from pathlib import Path

from .corpus import digest


def klan_batch(cli, docs):
    if not docs:
        return {}, {}
    cli = Path(cli).resolve()
    # Canonical words are joined with one space, documents by a hard paragraph break.
    start, end = {}, {}
    buf = bytearray()
    for doc in docs:
        uid = doc["id"]
        if buf:
            buf.extend(b"\n\n")
        for i, tok in enumerate(doc["tokens"]):
            if i:
                buf.extend(b" ")
            start[len(buf)] = (uid, i)
            buf.extend(tok.encode("utf8"))
            end[len(buf)] = (uid, i + 1)
    result = subprocess.run(
        [str(cli), "analyze", "--mode", "full"],
        input=bytes(buf),
        env={k: v for k, v in os.environ.items() if k.upper() != "OPENROUTER_API_KEY"},
        cwd=cli.parents[2],
        capture_output=True,
        timeout=240,
        check=True,
    )
    response = json.loads(result.stdout)
    if response["lemmatizer"] != "dialing" or response.get("cancelled"):
        raise ValueError("Dialing required for this experiment")
    groups = {doc["id"]: {"word": set(), "phrase": set()} for doc in docs}
    unmatched = 0
    for m in response["mentions"]:
        a, b = m["start"], m["end"]
        if (
            not 0 <= a < b <= len(buf)
            or buf[a:b].decode("utf8") != m["surface"]
            or "\n\n" in m["surface"]
        ):
            raise ValueError("Invalid KLAN offsets")
        if a not in start or b not in end:
            unmatched += 1
            continue
        uid, i = start[a]
        other, j = end[b]
        if uid != other or j <= i:
            raise ValueError("Cross-document span")
        groups[uid][m["kind"]].add((i, j))
    return groups, {
        "mode": "full",
        "lemmatizer": "dialing",
        "cli_sha256": digest(cli.read_bytes()),
        "input_sha256": digest(buf),
        "unaligned": unmatched,
    }


def benchmark(cli, docs):
    cand, meta = klan_batch(cli, docs)
    slices = {
        "single_tokens": [0, 0, 0],
        "phrases": [0, 0, 0],
        "windows_2_4": [0, 0, 0],
        "combined": [0, 0, 0],
    }

    def tally(key, pred, ref):
        v = slices[key]
        v[0] += len(pred)
        v[1] += len(pred & ref)
        v[2] += len(ref)

    for doc in docs:
        row = cand[doc["id"]]
        gold = set(map(tuple, doc["terms"]))
        single = {(i, j) for i, j in gold if j - i == 1}
        n = len(doc["tokens"])
        windows = {(i, i + k) for k in (2, 3, 4) for i in range(n - k + 1)}
        tally("single_tokens", row["word"], single)
        tally("phrases", row["phrase"], gold - single)
        tally("windows_2_4", windows, gold - single)
        tally("combined", row["word"] | row["phrase"], gold)
    return {
        "meta": meta,
        "ids": [d["id"] for d in docs],
        "results": {
            name: {
                "proposals": p,
                "exact": tp,
                "gold": g,
                "coverage": tp / g if g else None,
            }
            for name, (p, tp, g) in slices.items()
        },
    }
