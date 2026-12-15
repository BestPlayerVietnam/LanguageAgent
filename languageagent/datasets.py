"""Reproducible local conversion of Inscriptor DocIE_CL and FactRuEval-2016."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from .corpus import SPLITS, digest

INSCRIPTOR_REV = "6005d3326a0cece2d8a1e76faff40f97cad3e12e"
FACTRUEVAL_REV = "dfe96237fce79fde13b2021d1938587e4ea3042e"
INSCRIPTOR_REPO = (
    "https://github.com/Inscriptor/approach-to-IE-based-on-a-chain-of-LLMs"
)
FACTRUEVAL_REPO = "https://github.com/dialogue-evaluation/factRuEval-2016"
SOURCES = {
    "inscriptor": {
        "revision": INSCRIPTOR_REV,
        "url": (
            "https://raw.githubusercontent.com/Inscriptor/approach-to-IE-based-on-a-chain-of-LLMs/"
            f"{INSCRIPTOR_REV}/ents/doc/articles_dataset.json"
        ),
        "file": "articles_dataset.json",
        "sha256": "53ae3dc5b00c61bde2d35057a1980f38cce260bd7e02749eca2fd351109daff9",
        "license": "CC-BY-4.0",
        "license_url": f"{INSCRIPTOR_REPO}/blob/{INSCRIPTOR_REV}/LICENSE",
        "publication": "https://dialogue-conf.org/wp-content/uploads/2025/06/SidorovaEAetal.058.pdf",
    },
    "factrueval": {
        "revision": FACTRUEVAL_REV,
        "url": f"https://codeload.github.com/dialogue-evaluation/factRuEval-2016/zip/{FACTRUEVAL_REV}",
        "file": "factrueval-2016.zip",
        "sha256": "1c8f84b9831021fe2b4e4fc6e25ddbb1eb7c0972a029c09b8e5e8aab7fffc804",
        "license": "MIT (upstream repository license; underlying texts not separately adjudicated)",
        "license_url": f"{FACTRUEVAL_REPO}/blob/{FACTRUEVAL_REV}/LICENSE",
        "publication": "https://dialogue-conf.org/media/3430/starostinaetal.pdf",
    },
}
TOKEN = re.compile(r"\w+|[^\w\s]")
SCHEMA = "languageagent-external-ner-v1"
FACT_LABELS = frozenset({"Person", "Location", "Org", "LocOrg", "Project", "Facility"})


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def source_bytes(name, filename, download=False):
    metadata = SOURCES[name]
    filename = Path(filename)
    if name == "inscriptor" and filename.is_dir():
        filename = filename / "ents" / "doc" / metadata["file"]
        download = False
    if filename.exists() or not download:
        raw = filename.read_bytes()
    else:
        with urlopen(metadata["url"], timeout=40) as response:
            raw = response.read()
        if source_hash(name, raw) == metadata["sha256"]:
            filename.parent.mkdir(parents=True, exist_ok=True)
            filename.write_bytes(raw)
    if source_hash(name, raw) != metadata["sha256"]:
        raise ValueError(f"{name}: source SHA-256 does not match the pinned revision")
    return raw.replace(b"\r\n", b"\n") if name == "inscriptor" else raw


def source_hash(name, raw):
    # Normalize Git checkout line endings in the JSON serialization, not the
    # escaped text or positions stored inside that JSON.
    if name == "inscriptor":
        raw = raw.replace(b"\r\n", b"\n")
    return digest(raw)


def fingerprint(text):
    """Group exact normalized copies without changing the byte or character offsets."""
    return digest(
        " ".join(unicodedata.normalize("NFC", text).casefold().split()).encode()
    )


def record(source, doc, fragment, text, offsets, entities, unresolved):
    typed = sorted({(e["tokens"][0], e["tokens"][1], e["type"]) for e in entities})
    spans = sorted({(a, b) for a, b, _ in typed})
    uid = doc if fragment is None else f"{doc}:{fragment:03}"
    return {
        "schema": SCHEMA,
        "source": source,
        "id": uid,
        "doc_id": doc,
        "source_doc_id": doc,
        "fragment_id": fragment,
        "text": text,
        "tokens": [text[a:b] for a, b in offsets],
        "token_offsets": [list(item) for item in offsets],
        "terms": [list(item) for item in spans],
        "typed_terms": [list(item) for item in typed],
        "entities": entities,
        "unresolved_entities": unresolved,
        "ner_ok": not unresolved,
        "relations": [],
        "re_ok": False,
    }


def entity(uid, label, text, offsets, first, last, **source_fields):
    start, end = offsets[first][0], offsets[last - 1][1]
    return {
        "id": uid,
        "type": label,
        "start": start,
        "end": end,
        "surface": text[start:end],
        "tokens": [first, last],
        **source_fields,
    }


def addresses(text, term):
    surface = term["value"]
    if not isinstance(surface, str) or not surface:
        return "invalid_surface", []
    if "start_pos" in term:
        start = term["start_pos"]
        if (
            type(start) is int
            and 0 <= start < len(text)
            and text.startswith(surface, start)
        ):
            return "given_exact", [start]
        return "invalid_explicit_position", []
    matches = [hit.start() for hit in re.finditer(f"(?={re.escape(surface)})", text)]
    if len(matches) == 1:
        return "unique_literal", matches
    return ("ambiguous_literal" if matches else "missing_literal"), matches


def relationship_endpoints(source_terms, relation, resolved):
    status = {}
    for side in ("term1", "term2"):
        source = relation[side]
        matches = [
            ordinal
            for ordinal, term in enumerate(source_terms)
            if all(key in term and term[key] == value for key, value in source.items())
        ]
        if len(matches) != 1:
            status[side] = {
                "status": "ambiguous" if matches else "missing",
                "records": matches,
            }
        else:
            local_id = resolved.get(matches[0])
            status[side] = {
                "status": "resolved" if local_id else "unresolved_boundary",
                "records": matches,
                "entity_id": local_id,
            }
    return status


def inscriptor_fragment(doc, ordinal, source):
    text = source["text"]
    if not isinstance(text, str):
        raise TypeError(f"{doc}/{ordinal}: expected a text fragment")
    offsets = [item.span() for item in TOKEN.finditer(text)]
    if not offsets:
        raise ValueError(f"{doc}/{ordinal}: empty tokenization")
    starts = {a: i for i, (a, _) in enumerate(offsets)}
    ends = {b: i + 1 for i, (_, b) in enumerate(offsets)}
    entities, unresolved, resolved = [], [], {}
    stats = Counter()
    for index, term in enumerate(source["terms"]):
        status, matches = addresses(text, term)
        stats[status] += 1
        label = term.get("class")
        rejection = status
        if status in {"given_exact", "unique_literal"}:
            start = matches[0]
            end = start + len(term["value"])
            if not isinstance(label, str) or not label.strip():
                rejection = "invalid_source_type"
            elif start not in starts or end not in ends:
                rejection = "unaligned_token_boundary"
            else:
                uid = f"term-{index}"
                entities.append(
                    entity(
                        uid,
                        label,
                        text,
                        offsets,
                        starts[start],
                        ends[end],
                        source_record=index,
                        source_index=term.get("index"),
                        address_status=status,
                        source_annotation=term,
                    )
                )
                resolved[index] = uid
                continue
        unresolved.append(
            {
                "record": index,
                "reason": rejection,
                "source": term,
                "candidate_starts": matches,
            }
        )
    row = record("inscriptor", doc, ordinal, text, offsets, entities, unresolved)
    row["source_relations"] = source["relations"]
    row["relation_audit"] = [
        relationship_endpoints(source["terms"], relation, resolved)
        for relation in source["relations"]
    ]
    return row, stats


def basic_stats(rows):
    labels = Counter(label for row in rows for _, _, label in row["typed_terms"])
    return {
        "docs": len(rows),
        "source_docs": len({row["source_doc_id"] for row in rows}),
        "terms": sum(len(row["terms"]) for row in rows),
        "typed_terms": sum(labels.values()),
        "types": dict(sorted(labels.items())),
        "re_docs": 0,
        "relations": 0,
    }


def diagnostics(rows):
    reasons = Counter(
        item["reason"] for row in rows for item in row["unresolved_entities"]
    )
    accepted = sum(len(row["entities"]) for row in rows)
    occurrence_types = Counter(
        entity["type"] for row in rows for entity in row["entities"]
    )
    return {
        "records": accepted + sum(reasons.values()),
        "resolved_records": accepted,
        "unresolved_reasons": dict(sorted(reasons.items())),
        "duplicate_typed_boundaries": accepted
        - sum(len(row["typed_terms"]) for row in rows),
        "complete_projection": basic_stats([row for row in rows if row["ner_ok"]]),
        "resolved_types": dict(sorted(occurrence_types.items())),
    }


def write_collection(folder, source, subsets, **details):
    manifest = {
        "schema": SCHEMA,
        "dataset": source,
        **SOURCES[source],
        **details,
        "splits": {},
    }
    ids = [row["id"] for name in SPLITS for row in subsets[name]]
    if len(ids) != len(set(ids)):
        raise ValueError("A data row identifier is repeated")
    docs = {name: {row["source_doc_id"] for row in subsets[name]} for name in SPLITS}
    if len(set.union(*docs.values())) != sum(map(len, docs.values())):
        raise ValueError("A source document crosses partitions")
    copies = {
        name: {fingerprint(row["text"]) for row in subsets[name]} for name in SPLITS
    }
    if len(set.union(*copies.values())) != sum(map(len, copies.values())):
        raise ValueError("A normalized exact text copy crosses partitions")
    for name in SPLITS:
        part = subsets[name]
        filename = folder / f"{name}.json"
        write_json(filename, part)
        manifest["splits"][name] = {
            **basic_stats(part),
            "ids": [row["id"] for row in part],
            "source_doc_ids": sorted(docs[name]),
            "sha256": digest(filename.read_bytes()),
        }
    write_json(folder / "manifest.json", manifest)
    return manifest


def prepare_inscriptor(raw, out):
    raw_articles = json.loads(raw)["articles"]
    articles = {}
    for article_group in raw_articles:
        for name, fragments in article_group.items():
            if name in articles or not re.fullmatch(r"text_\d+", name):
                raise ValueError("Invalid or duplicate Inscriptor article ID")
            articles[name] = fragments
    order = sorted(articles)
    if len(order) != len(SPLITS):
        raise ValueError(
            "The exploratory rotation requires exactly three source articles"
        )
    all_rows, audit = {}, {}
    for doc in order:
        stats = Counter()
        rows = []
        for ordinal, fragment in enumerate(articles[doc]):
            row, fragment_stats = inscriptor_fragment(doc, ordinal, fragment)
            rows.append(row)
            stats.update(fragment_stats)
        all_rows[doc] = rows
        endpoints = Counter(
            verdict["status"]
            for row in rows
            for relationship in row["relation_audit"]
            for verdict in relationship.values()
        )
        audit[doc] = {
            "fragments": len(rows),
            "source_relations": sum(map(len, (r["source_relations"] for r in rows))),
            "source_types": dict(
                sorted(
                    Counter(
                        term["class"]
                        for fragment in articles[doc]
                        for term in fragment["terms"]
                    ).items()
                )
            ),
            "address_status": dict(sorted(stats.items())),
            "relation_endpoint_status": dict(sorted(endpoints.items())),
            **diagnostics(rows),
        }
    article_groups = defaultdict(set)
    for doc, rows in all_rows.items():
        for row in rows:
            article_groups[fingerprint(row["text"])].add(doc)
    shared = {value for value, groups in article_groups.items() if len(groups) > 1}
    eligible = {}
    for doc, rows in all_rows.items():
        eligible[doc] = [
            row
            for row in rows
            if row["ner_ok"] and fingerprint(row["text"]) not in shared
        ]
        audit[doc]["cross_article_copy_fragments"] = sum(
            fingerprint(row["text"]) in shared for row in rows
        )
        audit[doc]["eligible_fragments"] = len(eligible[doc])
    write_json(
        out / "fragments.json", [row for rows in all_rows.values() for row in rows]
    )
    folds = {}
    for offset, test in enumerate(order):
        # Rotate these source articles once through each role; no score or label determines assignment.
        train, val = order[(offset + 1) % len(order)], order[(offset + 2) % len(order)]
        name = f"fold-{test}"
        assignment = dict(zip(SPLITS, (train, val, test), strict=True))
        result = write_collection(
            out / name,
            "inscriptor",
            {split: eligible[doc] for split, doc in assignment.items()},
            evaluation="exploratory_article_rotation",
            fold=name,
            assignment=assignment,
        )
        folds[name] = {
            "assignment": assignment,
            "documents": {
                split: info["docs"] for split, info in result["splits"].items()
            },
        }
    overview = {
        "schema": SCHEMA,
        "dataset": "inscriptor",
        **SOURCES["inscriptor"],
        "evaluation": "exploratory_article_rotation",
        "articles": audit,
        "folds": folds,
        "cross_article_exact_copy_groups": len(shared),
        "fragments_sha256": digest((out / "fragments.json").read_bytes()),
    }
    write_json(out / "manifest.json", overview)
    return overview


def token_rows(text, raw):
    result, positions = [], {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        uid, raw_start, size, word = line.split(maxsplit=3)
        start, end = int(raw_start), int(raw_start) + int(size)
        if (
            uid in positions
            or not 0 <= start < end <= len(text)
            or text[start:end] != word
            or (result and start < result[-1][1])
        ):
            raise ValueError("Invalid FactRuEval token range, identity or surface")
        positions[uid] = len(result)
        result.append((start, end))
    if not result:
        raise ValueError("Empty FactRuEval token sequence")
    return result, positions


def span_rows(raw, offsets, positions):
    spans = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        body, delimiter, comments = line.partition("#")
        uid, label, start, size, first_uid, ntokens = body.split()
        count, start = int(ntokens), int(start)
        end = start + int(size)
        if count < 1:
            raise ValueError("Invalid FactRuEval span length")
        token_ids = comments.split(maxsplit=count)[:count]
        token_positions = [positions.get(token_id) for token_id in token_ids]
        first = positions.get(first_uid)
        span = {"id": uid, "source_chars": [start, end], "source_token_ids": token_ids}
        if (
            not delimiter
            or first is None
            or first + count > len(offsets)
            or token_positions != list(range(first, first + count))
        ):
            span["reason"] = "conflicting_span_token_references"
        elif [offsets[first][0], offsets[first + count - 1][1]] != [start, end]:
            span["reason"] = "conflicting_span_character_offsets"
        else:
            span["tokens"] = [first, first + count]
        previous = spans.get(uid)
        if previous is None:
            spans[uid] = span | {"source_span_types": [label]}
        elif "alternatives" in previous:
            previous["alternatives"].append(span | {"source_span_types": [label]})
        else:
            past = {
                name: value
                for name, value in previous.items()
                if name != "source_span_types"
            }
            if past == span:
                previous["source_span_types"] = sorted(
                    set(previous["source_span_types"]) | {label}
                )
            else:
                spans[uid] = {
                    "id": uid,
                    "reason": "conflicting_span_id",
                    "alternatives": [previous, span | {"source_span_types": [label]}],
                }
    return spans


def fact_document(doc, split, files):
    text = files["txt"]
    offsets, positions = token_rows(text, files["tokens"])
    spans = span_rows(files["spans"], offsets, positions)
    entities, unresolved = [], []
    seen = set()
    for line in files["objects"].splitlines():
        if not line.strip():
            continue
        uid, label, *references = line.partition("#")[0].split()
        if uid in seen or not references or label not in FACT_LABELS:
            raise ValueError(f"{doc}: invalid or duplicate FactRuEval object")
        seen.add(uid)
        components = [spans[item] for item in references if item in spans]
        if len(components) != len(references) or any(
            "reason" in span for span in components
        ):
            unresolved.append(
                {
                    "id": uid,
                    "class": label,
                    "source_span_ids": references,
                    "reason": "missing_or_conflicting_source_span",
                    "components": components,
                }
            )
            continue
        ranges = sorted({tuple(span["tokens"]) for span in components})
        first, last = ranges[0][0], max(end for _, end in ranges)
        # Published Mention.toInterval projects a mention to its first/last
        # component boundaries. Keep the actual span union separately.
        covered = {token for a, b in ranges for token in range(a, b)}
        entities.append(
            entity(
                uid,
                label,
                text,
                offsets,
                first,
                last,
                components=components,
                discontinuous=len(covered) != last - first,
            )
        )
    row = record("factrueval", doc, None, text, offsets, entities, unresolved)
    row["source_partition"] = split
    row["source_span_issues"] = [span for span in spans.values() if "reason" in span]
    row["source_span_type_variants"] = [
        span for span in spans.values() if len(span.get("source_span_types", [])) > 1
    ]
    row["source_facts"] = files.get("facts", "")
    return row


def fact_archive(raw):
    pattern = re.compile(r"[^/]+/(devset|testset)/(book_\d+)\.txt")
    rows = []
    with ZipFile(BytesIO(raw)) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate ZIP entry")
        for filename in sorted(names):
            match = pattern.fullmatch(filename)
            if match:
                stem = filename.removesuffix(".txt")
                files = {
                    ext: archive.read(f"{stem}.{ext}").decode("utf-8-sig")
                    for ext in ("txt", "tokens", "spans", "objects", "facts")
                }
                rows.append(fact_document(match[2], match[1], files))
    counts = Counter(row["source_partition"] for row in rows)
    if counts != {"devset": 122, "testset": 132}:
        raise ValueError(f"Unexpected FactRuEval annotated document counts: {counts}")
    return rows


def fact_subsets(rows):
    test_rows = [row for row in rows if row["source_partition"] == "testset"]
    test_ids = {row["id"] for row in test_rows}
    test_copies = {fingerprint(row["text"]) for row in test_rows}
    dev_groups = defaultdict(list)
    blocked = []
    for row in rows:
        if row["source_partition"] != "devset":
            continue
        key = fingerprint(row["text"])
        if key in test_copies or row["id"] in test_ids:
            blocked.append(row["id"])
        elif row["ner_ok"]:
            dev_groups[key].append(row)
    keys = sorted(
        dev_groups,
        key=lambda key: digest(f"factrueval-dev-partition-v1/{key}".encode()),
    )
    cutoff = len(keys) // 5
    subsets = {
        "train": [row for key in keys[cutoff:] for row in dev_groups[key]],
        "val": [row for key in keys[:cutoff] for row in dev_groups[key]],
        "test": [row for row in test_rows if row["ner_ok"]],
    }
    return subsets, blocked


def prepare_factrueval(raw, out):
    rows = fact_archive(raw)
    subsets, blocked = fact_subsets(rows)
    write_json(out / "documents.json", rows)
    return write_collection(
        out,
        "factrueval",
        subsets,
        evaluation="strict_envelope_ner_not_official_t1",
        source_partitions={
            name: {
                "documents": len(part),
                **diagnostics(part),
                "source_span_type_variant_ids": sum(
                    len(row["source_span_type_variants"]) for row in part
                ),
                "source_span_issues": dict(
                    sorted(
                        Counter(
                            s["reason"]
                            for row in part
                            for s in row["source_span_issues"]
                        ).items()
                    )
                ),
                "discontinuous_projected_objects": dict(
                    sorted(
                        Counter(
                            e["type"]
                            for row in part
                            for e in row["entities"]
                            if e["discontinuous"]
                        ).items()
                    )
                ),
            }
            for name in ("devset", "testset")
            for part in ([row for row in rows if row["source_partition"] == name],)
        },
        excluded_dev_copies_of_test=blocked,
        documents_sha256=digest((out / "documents.json").read_bytes()),
    )


def prepare(name, source, out, *, download=False):
    raw = source_bytes(name, source, download)
    converter = prepare_inscriptor if name == "inscriptor" else prepare_factrueval
    return converter(raw, Path(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(SOURCES))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--download",
        action="store_true",
        help="fetch the pinned public source if absent",
    )
    args = parser.parse_args()
    cache = Path("data/external")
    source = args.source or cache / "raw" / SOURCES[args.dataset]["file"]
    out = args.out or cache / args.dataset
    try:
        result = prepare(args.dataset, source, out, download=args.download)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    partitions = result.get("splits")
    overview = (
        {name: data["docs"] for name, data in partitions.items()}
        if partitions is not None
        else result["folds"]
    )
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "manifest": str(out / "manifest.json"),
                "partitions": overview,
            },
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
