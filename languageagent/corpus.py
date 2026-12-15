"""Strict ingestion of the published RuSERRC v2 ZIP. Never unpack archive paths."""

import csv
import hashlib
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

REV = "dc70a3d2080ae3021805caf08ee2c38fe5bcd6d5"
SHA = "ee7ad7ae5af703c3cff1b650d8c5e575ca61e524e7025139fb3e97e8070aaa8d"
SOURCE = f"https://raw.githubusercontent.com/iis-research-team/ruserrc-dataset/{REV}/ruserrc-v2/ruserrc_v2.zip"
LABELS = ("USAGE", "ISA", "PART_OF", "SYNONYMS", "TOOL", "CAUSE", "COMPARE")
SPLITS = ("train", "val", "test")


def digest(x):
    return hashlib.sha256(x).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def parse_bio(rows):
    tokens, spans = [], []
    for i, row in enumerate(rows):
        word, tag = row["token"], row["tag"]
        if str(i) != row["id"] or not word or not word.strip():
            raise ValueError(f"invalid token at {i}")
        if tag == "B-TERM":
            spans.append([i, i + 1])
        elif tag == "I-TERM":
            if not spans or spans[-1][1] != i:
                raise ValueError(f"orphan I at {i}")
            spans[-1][1] += 1
        elif tag != "O":
            raise ValueError(f"unknown BIO tag {tag!r} at {i}")
        tokens.append(word)
    return tokens, spans


def prepare(archive, folder):
    if digest(archive.read_bytes()) != SHA:
        raise ValueError("RuSERRC v2 ZIP hash mismatch")
    docs, rejected, relation_issues = {}, {}, []
    seen = set()
    raw_relations = 0
    with ZipFile(archive) as z:

        def stream(name):
            return io.StringIO(z.read("ruserrc_v2/" + name).decode("utf-8-sig"))

        for name in sorted(z.namelist()):
            if not re.fullmatch(r"ruserrc_v2/texts/\d+_\d+\.csv", name):
                continue
            uid = Path(name).stem
            try:
                tokens, spans = parse_bio(csv.DictReader(stream(f"texts/{uid}.csv")))
            except ValueError as exc:
                rejected[uid] = str(exc)
                continue
            fingerprint = digest(" ".join(tokens).casefold().encode())
            if fingerprint in seen:
                raise ValueError("Duplicate text, regroup before splitting")
            seen.add(fingerprint)
            docs[uid] = {
                "id": uid,
                "tokens": tokens,
                "terms": spans,
                "relations": [],
                "re_ok": True,
            }
        relation_docs = set()
        for row in csv.DictReader(stream("relations.csv")):
            uid = row["Filename"]
            if uid in relation_docs or (uid not in docs and uid not in rejected):
                raise ValueError(f"unexpected relation document {uid}")
            relation_docs.add(uid)
            for item in row["Relations"].split(";"):
                if not item.strip():
                    continue
                raw_relations += 1
                if uid in rejected:
                    continue
                doc = docs[uid]
                m = re.fullmatch(r"\s*(\w+)\s*\((\d+):(\d+)\)\s*", item)
                starts = {x for x, _ in doc["terms"]}
                if not m or m[1] not in LABELS or not {int(m[2]), int(m[3])} <= starts:
                    doc["re_ok"] = False
                    relation_issues.append([uid, item, "invalid relation or argument"])
                    continue
                rel = [int(m[2]), int(m[3]), m[1]]
                if rel in doc["relations"]:
                    relation_issues.append([uid, item, "duplicate"])
                    continue
                doc["relations"].append(rel)
        for uid in docs.keys() - relation_docs:
            docs[uid]["re_ok"] = False
            relation_issues.append([uid, "", "unannotated"])
    # Split by entire documents, once, independently of optimization seeds.
    keys = sorted(docs, key=lambda x: digest(("LA-v1/" + x).encode()))
    if len(keys) + len(rejected) != 136:
        raise ValueError("Unexpected document count")
    report = {
        "sha256": SHA,
        "source": SOURCE,
        "rejected": rejected,
        "raw_relations": raw_relations,
        "relation_issues": relation_issues,
        "splits": {},
    }
    for name, ids in zip(SPLITS, (keys[48:], keys[24:48], keys[:24])):
        part = [docs[i] for i in ids]
        save(folder / f"{name}.json", part)
        report["splits"][name] = {
            "ids": ids,
            "docs": len(part),
            "terms": sum(len(d["terms"]) for d in part),
            "re_docs": sum(d["re_ok"] for d in part),
            "relations": sum(len(d["relations"]) for d in part if d["re_ok"]),
            "sha256": digest((folder / f"{name}.json").read_bytes()),
        }
    save(folder / "manifest.json", report)
    return report


def split(folder, name, task, n=0):
    manifest = read(folder / "manifest.json")
    groups = [set(manifest["splits"][s]["ids"]) for s in SPLITS]
    if len(set.union(*groups)) != sum(map(len, groups)):
        raise ValueError("Document appears in more than one split")
    path = folder / f"{name}.json"
    if digest(path.read_bytes()) != manifest["splits"][name]["sha256"]:
        raise ValueError("Data split changed")
    raw = read(path)
    if [d["id"] for d in raw] != manifest["splits"][name]["ids"]:
        raise ValueError("Manifest/data mismatch")
    docs = [d for d in raw if task == "ner" or d["re_ok"]]
    if n < 0 or n > len(docs):
        raise ValueError(f"Bad size {n} for {name}")
    return docs[: n or None]
