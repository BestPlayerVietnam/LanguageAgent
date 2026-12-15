"""Strictly import the laboratory's separate, provenance-limited TERM BIO reserve."""

import argparse
import json
import re
from collections import Counter
from itertools import groupby
from pathlib import Path

from .corpus import digest
from .datasets import INSCRIPTOR_REPO, INSCRIPTOR_REV, SOURCES, fingerprint, write_json

COLLECTION_SHA256 = "764dc2693868e3855b98ccb0f87614e429eb4d3dec8940f3fcd529116066cc07"
LICENSE_SHA256 = "95df2e9564862e51d69683a899b6dcc8218d577057bdf67322880769ff85f29e"
NAME = re.compile(r"dataset_\d+\.txt")
HEADER = re.compile(r"^[ \t]*#[ \t]*text[ \t]*= ?")
TAGS = frozenset({"B-TERM", "I-TERM", "O"})
SCHEMA = "languageagent-lab-bio-reserve-v1"


def blocks(content):
    for blank, lines in groupby(
        enumerate(content.split("\n"), 1), lambda item: not item[1].strip()
    ):
        if not blank:
            yield list(lines)


def columns(line):
    parts = line.split()
    return parts if len(parts) == 2 and parts[1] in TAGS else None


def header_offsets(text, tokens):
    """Accept a header only when its full surface is accounted for by the BIO tokens."""
    offsets = []
    cursor = 0
    for token in tokens:
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith(token, cursor):
            return None
        end = cursor + len(token)
        offsets.append([cursor, end])
        cursor = end
    return None if text[cursor:].strip() else offsets


def parse_block(block):
    data = [columns(line) for _, line in block]
    header = HEADER.match(block[0][1])
    has_header = header is not None
    rows = data[1:] if has_header else data
    if not rows:
        return None, [{"line": block[0][0], "reason": "no_bio_rows"}]
    if any(item is None for item in rows):
        reasons = []
        for (number, line), item in zip(block[int(has_header) :], rows, strict=True):
            if item is None:
                fields = line.split()
                tag = fields[-1]
                reason = (
                    "unsupported_bio_tag"
                    if len(fields) == 2
                    and re.fullmatch(
                        r"[BIO](?:-[\w-]+)?",
                        tag,
                    )
                    else "non_bio_line"
                )
                reasons.append({"line": number, "reason": reason})
        return None, reasons
    tokens, tags = zip(*rows, strict=True)
    spans = []
    open_span = False
    for i, tag in enumerate(tags):
        if tag == "B-TERM":
            spans.append([i, i + 1])
            open_span = True
        elif tag == "I-TERM":
            if not open_span:
                return None, [
                    {"line": block[i + int(has_header)][0], "reason": "orphan_inside"}
                ]
            spans[-1][1] = i + 1
        else:
            open_span = False
    text = block[0][1][header.end() :] if header else None
    offsets = header_offsets(text, tokens) if has_header else None
    if has_header and offsets is None:
        return None, [{"line": block[0][0], "reason": "header_surface_mismatch"}]
    return {
        "tokens": list(tokens),
        "bio": list(tags),
        "terms": spans,
        "typed_terms": [[a, b, "TERM"] for a, b in spans],
        "text": text,
        "token_offsets": offsets,
        "relations": [],
        "re_ok": False,
        "source_line_start": block[0][0],
        "source_line_end": block[-1][0],
        "source_address": "verified_header" if has_header else "bio_rows_only",
    }, []


def read_sources(root):
    root = Path(root)
    if (root / "terms").is_dir():
        root = root / "terms"
    files = sorted(path for path in root.glob("*.txt") if NAME.fullmatch(path.name))
    if len(files) != 85:
        raise ValueError("Expected the 85 named laboratory BIO files")
    payloads = {}
    checksums = []
    for filename in files:
        raw = filename.read_bytes()
        normalized = raw.replace(b"\r\n", b"\n")
        sha = digest(normalized)
        payloads[filename.name] = {
            "bytes": len(raw),
            "raw_sha256": digest(raw),
            "lf_sha256": sha,
            "content": normalized.decode("utf-8-sig"),
        }
        checksums.append(f"{filename.name} {sha}\n")
    if digest("".join(checksums).encode()) != COLLECTION_SHA256:
        raise ValueError(
            "Laboratory BIO collection differs from the pinned LF inventory"
        )
    license_file = root.parent / "LICENSE"
    if (
        not license_file.is_file()
        or digest(license_file.read_bytes().replace(b"\r\n", b"\n")) != LICENSE_SHA256
    ):
        raise ValueError(
            "Expected the pinned upstream LICENSE beside the terms directory"
        )
    return payloads


def prepare(source, out):
    files = read_sources(source)
    accepted = []
    audit = {}
    issues = Counter()
    tag_counts = Counter()
    addresses = Counter()
    copies = Counter()
    for filename, item in files.items():
        doc = Path(filename).stem
        summary = {key: value for key, value in item.items() if key != "content"}
        summary.update(blocks=0, accepted=0, rejected=[])
        for i, block in enumerate(blocks(item["content"]), 1):
            summary["blocks"] += 1
            row, failed = parse_block(block)
            if row is None:
                summary["rejected"].append({"block": i, "issues": failed})
                issues.update({issue["reason"] for issue in failed})
                continue
            summary["accepted"] += 1
            addresses[row["source_address"]] += 1
            tag_counts.update(row["bio"])
            copies[fingerprint(" ".join(row["tokens"]))] += 1
            accepted.append(
                {
                    "id": f"{doc}:{i:03}",
                    "source_doc_id": doc,
                    "source_file": filename,
                    "schema": SCHEMA,
                    **row,
                }
            )
        audit[filename] = summary
    out = Path(out)
    blocks_file = out / "reserve.json"
    write_json(blocks_file, accepted)
    manifest = {
        "schema": SCHEMA,
        "status": "development_reserve_without_partitions",
        "revision": INSCRIPTOR_REV,
        "source": f"{INSCRIPTOR_REPO}/tree/{INSCRIPTOR_REV}/terms",
        "license": "CC-BY-4.0",
        "license_url": SOURCES["inscriptor"]["license_url"],
        "license_sha256_lf": LICENSE_SHA256,
        "collection_sha256_lf_inventory": COLLECTION_SHA256,
        "reserve_sha256": digest(blocks_file.read_bytes()),
        "files": len(files),
        "files_with_accepted_blocks": sum(
            item["accepted"] > 0 for item in audit.values()
        ),
        "blocks": sum(item["blocks"] for item in audit.values()),
        "accepted_blocks": len(accepted),
        "rejected_blocks": sum(len(item["rejected"]) for item in audit.values()),
        "rejected_blocks_by_reason": dict(sorted(issues.items())),
        "source_addresses": dict(sorted(addresses.items())),
        "tokens": sum(tag_counts.values()),
        "terms": sum(len(row["terms"]) for row in accepted),
        "tag_counts": dict(sorted(tag_counts.items())),
        "duplicate_token_sequence_groups": sum(count > 1 for count in copies.values()),
        "duplicate_token_sequence_excess": sum(count - 1 for count in copies.values()),
        "file_audit": audit,
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="local pinned repository or terms directory",
    )
    parser.add_argument("--out", type=Path, default=Path("data/external/lab-bio"))
    args = parser.parse_args()
    try:
        manifest = prepare(args.source, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in (
                    "status",
                    "files",
                    "accepted_blocks",
                    "rejected_blocks",
                    "tokens",
                    "terms",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
