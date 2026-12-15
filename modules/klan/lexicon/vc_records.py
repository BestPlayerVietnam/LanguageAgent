"""Source-addressable records from the audited Windows .vc layout."""

from codecs import lookup
from collections import Counter

from .model import LexiconError
from .vc_audit import _BUCKETS, _Text, _read_archive

_WORD_SECTIONS = tuple(f"words_{bucket}" for bucket in _BUCKETS)
_PHRASE_SECTIONS = tuple(f"phrases_{bucket}" for bucket in _BUCKETS)
RECORD_SECTIONS = ("semantic_rules", "themes", *_WORD_SECTIONS, *_PHRASE_SECTIONS, "synonymy")
_CONCEPT_FLAGS = ("same_exists", "stop", "fixed", "expert", "deleted", "edited", "new", "prediction")
_THEME_TYPES = {
    0: "THEME_TYPE_BASE",
    1: "THEME_TYPE_STAT",
    2: "THEME_TYPE_STAT_HEAD",
    3: "THEME_TYPE_ATTR",
    4: "THEME_TYPE_ATTR_VAL",
    5: "THEME_TYPE_SEM",
    6: "THEME_TYPE_ATTR_INTVAL",
    7: "THEME_TYPE_SIN",
}


def _encoding_name(encoding):
    if encoding is None:
        return None
    try:
        name = lookup(encoding).name
        "".encode(name)
    except LookupError as error:
        raise LexiconError(f"unknown text encoding {encoding!r}") from error
    return name


def _json_fields(value, encoding, section):
    if isinstance(value, _Text):
        result = {"offset": value.offset, "raw_hex": value.raw.hex()}
        if encoding is not None:
            try:
                decoded = value.raw.decode(encoding)
                encoded = decoded.encode(encoding)
                decoded.encode("utf-8")
            except (UnicodeError, LookupError) as error:
                raise LexiconError(f"{section} at byte {value.offset}: cannot decode and encode with {encoding}") from error
            if encoded != value.raw:
                raise LexiconError(f"{section} at byte {value.offset}: text is not byte-reversible with {encoding}")
            result["text"] = decoded
        return result
    if isinstance(value, list):
        return [_json_fields(item, encoding, section) for item in value]
    if isinstance(value, dict):
        return {key: _json_fields(item, encoding, section) for key, item in value.items()}
    return value


def _link_phrases(records):
    words = {bucket: records[f"words_{bucket}"] for bucket in _BUCKETS}
    unordered_tables = []
    for bucket, entries in words.items():
        # Word_less calls strcmp. Compare C string bytes, independent of the export encoding.
        names = [row["normal_form"].raw.split(b"\0", 1)[0] for row in entries if row["table"] == "same"]
        if any(left > right for left, right in zip(names, names[1:])):
            unordered_tables.append(bucket)

    rules = records["semantic_rules"]
    for section in _PHRASE_SECTIONS:
        for phrase in records[section]:
            phrase["rule_start"] = rules[phrase["rule_index"]]["start"]
            for component in phrase["components"]:
                bucket = component["word_bucket"]
                index = component["word_index"]
                entries = words[bucket]
                component["word_start"] = None
                if index >= len(entries):
                    component["link_status"] = "outside_word_table"
                elif entries[index]["table"] == "same" and bucket in unordered_tables:
                    component["link_status"] = "unordered_same_table"
                else:
                    component["link_status"] = "resolved"
                    component["word_start"] = entries[index]["start"]
    return unordered_tables


def _annotate_concepts_and_themes(records):
    themes = records["themes"]
    counts = Counter(theme["theme_id"] for theme in themes)
    starts = {theme["theme_id"]: theme["start"] for theme in themes if counts[theme["theme_id"]] == 1}
    for theme in themes:
        theme["theme_type_name"] = _THEME_TYPES.get(theme["theme_type"])
        theme["parent_starts"] = []
        for parent in theme["parent_ids"]:
            start = starts.get(parent)
            theme["parent_starts"].append(start if start is not None and start < theme["start"] else None)
    for section in (*_WORD_SECTIONS, *_PHRASE_SECTIONS):
        for row in records[section]:
            row["legacy_type_flags"] = [flag for bit, flag in enumerate(_CONCEPT_FLAGS)
                                        if row["legacy_type_bits"] & (1 << bit)]
            for statistic in row["statistics"]:
                statistic["theme_start"] = starts.get(abs(statistic["theme_key"]))
            groups = row["parameter_groups"]
            row["parameter_group_theme_starts"] = None if groups is None else [
                [starts.get(theme_id) for theme_id in group] for group in groups
            ]


def _link_synsets(records):
    counts = Counter()
    themes = {}
    concepts = {}
    for theme in records["themes"]:
        reference = theme["persistent_ref"]
        counts[reference] += 1
        themes[reference] = theme["start"]
    for section in (*_WORD_SECTIONS, *_PHRASE_SECTIONS):
        for row in records[section]:
            references = row["persistent_refs"]
            counts.update(references.values())
            concepts[references["concept_interface"]] = row["start"]
    counts.update(row["persistent_ref"] for row in records["synonymy"])

    def resolve(reference, locations):
        return locations.get(reference) if reference and counts[reference] == 1 else None

    for row in records["synonymy"]:
        row["descriptor_start"] = resolve(row["descriptor_ref"], concepts)
        row["member_starts"] = [resolve(reference, concepts) for reference in row["member_refs"]]
        for mode in ("included", "excluded"):
            row[f"{mode}_theme_starts"] = [resolve(reference, themes) for reference in row[f"{mode}_theme_refs"]]


def export_vc(path, *, encoding=None, sections=None):
    """Read a complete archive and project selected record sections into JSON data."""
    codec = _encoding_name(encoding)
    selected = set(RECORD_SECTIONS if sections is None else sections)
    unknown = selected.difference(RECORD_SECTIONS)
    if unknown:
        raise LexiconError(f"unknown archive record sections: {', '.join(sorted(unknown))}")
    source, records = _read_archive(path, capture=True)
    status = source["audit_status"]
    if status == "incomplete":
        issue = source["issue"]
        raise LexiconError(f"{issue['section']} at byte {issue['offset']}: {issue['reason']}")
    if status != "layout_complete":
        raise LexiconError(f"archive layout is {status}")

    unordered_tables = _link_phrases(records)
    _annotate_concepts_and_themes(records)
    _link_synsets(records)
    return {"schema": "klan-vc-records/1", "source": source, "text_encoding": codec,
            "unordered_same_word_tables": unordered_tables,
            "records": {section: _json_fields(records[section], codec, section)
                        for section in RECORD_SECTIONS if section in selected}}
