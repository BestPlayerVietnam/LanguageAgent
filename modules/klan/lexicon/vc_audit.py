"""Read-only structural audit of legacy 32-bit little-endian KLAN .vc versions 4 and 5."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from struct import Struct

from .legacy import _inspect_header

_U32 = Struct("<I")
_I32 = Struct("<i")
_BUCKETS = ("ordinary", "stop", "deleted")


class _Invalid(ValueError):
    pass


@dataclass(frozen=True)
class _Text:
    offset: int
    raw: bytes


class _Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 2

    @property
    def remaining(self):
        return len(self.data) - self.pos

    def take(self, size):
        if size > self.remaining:
            raise _Invalid("truncated field")
        start = self.pos
        self.pos += size
        return self.data[start:self.pos]

    def byte(self):
        return self.take(1)[0]

    def boolean(self):
        value = self.byte()
        if value > 1:
            raise _Invalid("invalid Boolean")
        return bool(value)

    def u32(self):
        return _U32.unpack(self.take(4))[0]

    def i32(self):
        return _I32.unpack(self.take(4))[0]

    def count(self, maximum=10_000_000, minimum_bytes=1):
        value = self.u32()
        if value > maximum or value * minimum_bytes > self.remaining:
            raise _Invalid("count exceeds source or remaining-byte bound")
        return value

    def index(self, size):
        value = self.u32()
        if value >= size:
            raise _Invalid("index outside its table")
        return value

    def string(self, maximum, optional=False):
        length = self.count(maximum)
        if length == 0 and optional:
            return None
        raw = self.take(length)
        if not raw or raw[-1] != 0:
            raise _Invalid("invalid NUL-terminated field")
        return raw[:-1]

    def text(self, maximum):
        offset = self.pos + _U32.size
        return _Text(offset, self.string(maximum))

    def string_list(self, *, table_size=None):
        self.boolean()
        self.boolean()
        count = self.count(minimum_bytes=4)
        for _ in range(count):
            if table_size is None:
                self.string(1024)
            else:
                self.index(table_size)
        return count


def _index_link(reader):
    count = reader.count(100_000, 4)
    for _ in range(count):
        if reader.u32() > 100_000:
            raise _Invalid("index link exceeds MAX_MID")


def _morphology(reader):
    parts = reader.count(10_000, 5)
    for _ in range(parts):
        reader.string(31)
    attributes = reader.count(10_000, 12)
    for _ in range(attributes):
        if reader.u32() > 1:
            raise _Invalid("unknown morphology attribute subtype")
        reader.string(63)
        reader.string(256, optional=True)

    values = reader.count(100_000, 9)
    for _ in range(values):
        reader.string(1023)
    values_by_attribute = Counter(reader.index(attributes) for _ in range(values))

    groups = reader.count(10_000, 8)
    paradigms = 0
    prefixed = 0
    for _ in range(groups):
        table_hint = reader.u32()
        attr_hint = reader.u32()
        if table_hint > 1_000_000 or attr_hint > attributes:
            raise _Invalid("invalid paradigm table header")
        reader.string(256, optional=True)
        if reader.u32() > 1_000_000:
            raise _Invalid("invalid paradigm length")
        prefix_count = reader.u32()
        if prefix_count > 1000:
            raise _Invalid("prefix count exceeds source bound")
        if prefix_count:
            reader.index(attributes)
        for _ in range(reader.count(attributes, 4)):
            reader.index(attributes)
        flexes = reader.string_list()
        items = reader.count(100_000, 8)
        paradigms += items
        for _ in range(items):
            kind, hint = reader.u32(), reader.u32()
            if kind > 1 or hint > 1000:
                raise _Invalid("unknown paradigm layout")
            forms = reader.string_list(table_size=flexes)
            reader.take(12)  # word_count, m_form_count, m_hash_sum
            for _ in range(forms):
                _index_link(reader)
            if kind:
                prefixed += 1
                for _ in range(reader.count(100_000, 12)):
                    reader.index(flexes)
                    reader.index(10_000)
                    _index_link(reader)

    types = reader.count(10_000, 21)
    for _ in range(types):
        if not reader.byte():
            raise _Invalid("empty morphology type identifier")
        reader.string(1023, optional=True)
        reader.index(parts)
        reader.index(groups + 1)  # group count is the native empty sentinel
        reader.u32()  # parent is a position, not a morphology type identifier
        for _ in range(reader.count(max(0, attributes - 1), 8)):
            attribute = reader.index(attributes)
            reader.index(values_by_attribute[attribute])
    return {"parts_of_speech": parts, "attributes": attributes, "values": values,
            "paradigm_tables": groups, "paradigms": paradigms, "prefixed_paradigms": prefixed,
            "morphology_types": types}


class _Audit:
    def __init__(self, reader, version, *, capture=False):
        self.reader = reader
        self.version = version
        self.sections = []
        self.diagnostics = Counter()
        self.references = {}
        self.theme_ids = set()
        self.word_counts = []
        self.rule_count = 0
        self.summed_total = 0
        self.current_section = ""
        self.records = {} if capture else None

    def section(self, name, read):
        self.current_section = name
        start = self.reader.pos
        fields = read()
        self.sections.append({"name": name, "start": start, "end": self.reader.pos, **fields})

    def save_reference(self, kind):
        identifier = self.reader.u32()
        if not identifier or identifier in self.references:
            self.diagnostics["zero_or_repeated_persistent_definition"] += 1
        self.references[identifier] = kind
        return identifier

    def record(self, read, index, **location):
        start = self.reader.pos
        fields = read()
        if self.records is not None:
            self.records[self.current_section].append({"index": index, "start": start, "end": self.reader.pos,
                                                       **location, **fields})

    def rules(self):
        rd = self.reader
        is_sorted, inverse = rd.boolean(), rd.boolean()
        self.rule_count = rd.count(minimum_bytes=4)

        def rule():
            return {"name": rd.text(1024)}

        for index in range(self.rule_count):
            self.record(rule, index)
        result = {"records": self.rule_count}
        if self.records is not None:
            result.update(is_sorted=is_sorted, inverse=inverse)
        return result

    def themes(self):
        rd = self.reader
        count = rd.count(500_000, 25)
        explicit_types, links = 0, 0

        def theme():
            nonlocal explicit_types, links
            reference = self.save_reference("theme")
            identifier = rd.u32()
            encoded = None
            if identifier == 0xFFFFFFFF:
                encoded = rd.take(4)
                # KNTheme::Load checks the low byte after casting to t_theme_type.
                if any(encoded[1:]):
                    self.diagnostics["theme_type_upper_bytes_ignored_by_windows_loader"] += 1
                if encoded[0] > 20:
                    raise _Invalid("theme type exceeds source bound")
                explicit_types += 1
                identifier = rd.u32()
            if identifier in self.theme_ids:
                self.diagnostics["duplicate_theme_id"] += 1
            self.theme_ids.add(identifier)
            name = rd.text(127)
            document_count, word_count = rd.u32(), rd.u32()
            parent_ids = [rd.u32() for _ in range(rd.count(minimum_bytes=4))]
            links += len(parent_ids)
            for parent in parent_ids:
                if parent == identifier or parent not in self.theme_ids:
                    self.diagnostics["parent_not_previously_registered"] += 1
            return {"persistent_ref": reference, "theme_id": identifier, "name": name,
                    "theme_type": encoded[0] if encoded is not None else 1,  # THEME_TYPE_STAT
                    "stored_type_hex": encoded.hex() if encoded is not None else None,
                    "document_count": document_count, "word_count": word_count, "parent_ids": parent_ids}

        for index in range(count):
            self.record(theme, index)
        return {"records": count, "explicit_type_records": explicit_types, "parent_links": links}

    def concept(self, kind):
        rd = self.reader
        references = {"concept_interface": self.save_reference("concept_interface"),
                      kind: self.save_reference(kind), "concept_base": self.save_reference("concept_base")}
        name = rd.text(128)
        type_bits, occurrences, documents = rd.byte(), rd.u32(), rd.u32()
        flag = rd.i32()
        if abs(flag) > 500_000 or abs(flag) * 16 > rd.remaining:
            raise _Invalid("invalid concept statistics count")
        statistics = []
        for _ in range(abs(flag)):
            key = rd.i32()
            if abs(key) not in self.theme_ids:
                self.diagnostics["unresolved_statistic_theme_id"] += 1
            statistic = {"theme_key": key, "occurrence_count": rd.u32(),
                         "document_count": rd.u32(), "expert_norm": rd.i32()}
            if key < 0:
                statistic["parameter_value"] = rd.text(127)
            if self.records is not None:
                statistics.append(statistic)
        parameter_groups = None
        if flag < 0:
            parameter_groups = []
            for _ in range(rd.count(500_000, 4)):
                group = []
                for _ in range(rd.count(500_000, 4)):
                    identifier = rd.u32()
                    if identifier not in self.theme_ids:
                        self.diagnostics["unresolved_parameter_group_theme_id"] += 1
                    if self.records is not None:
                        group.append(identifier)
                if self.records is not None:
                    parameter_groups.append(group)
        return {"persistent_refs": references, "normal_form": name, "legacy_type_bits": type_bits,
                "occurrence_count": occurrences, "document_count": documents,
                "statistics": statistics, "parameter_groups": parameter_groups}

    def word(self):
        fields = self.concept("word_interface")
        rd = self.reader
        return {**fields, "morphology_type_id": rd.byte(), "paradigm_id": rd.u32(), "flex_byte": rd.byte()}

    def phrase(self):
        fields = self.concept("phrase_interface")
        rd = self.reader
        components = []
        for _ in range(rd.count(100, 8)):
            bucket = rd.index(len(_BUCKETS))
            index = rd.u32()
            if index >= self.word_counts[bucket]:
                self.diagnostics["phrase_component_index_outside_word_bucket"] += 1
            components.append({"word_bucket": _BUCKETS[bucket], "word_index": index})
        return {**fields, "components": components, "rule_index": rd.index(self.rule_count)}

    def vocabulary(self, *, phrases):
        rd = self.reader
        if not rd.boolean():
            if not phrases:
                self.word_counts.append(0)
            return {"present": False, "records": 0}
        primary = rd.count(minimum_bytes=30)
        if phrases and primary == 0:
            return {"present": True, "primary": 0, "same": 0, "records": 0}
        read = self.phrase if phrases else self.word
        for index in range(primary):
            self.record(read, index, table="primary")
        same = rd.count(minimum_bytes=30)
        for index in range(same):
            self.record(read, primary + index, table="same")
        count_all = rd.u32()
        self.summed_total += count_all
        if not phrases:
            self.word_counts.append(primary + same)
        return {"present": True, "primary": primary, "same": same,
                "records": primary + same, "occurrence_total": count_all}

    def totals(self):
        result = {"stored_occurrence_total": self.reader.u32(), "sum_vocabulary_totals": self.summed_total,
                  "stored_document_total": None}
        if self.version == 5:
            result["stored_document_total"] = self.reader.u32()
        return result

    def synonymy(self):
        rd = self.reader
        count = rd.count(minimum_bytes=21)
        members = 0

        def synset():
            nonlocal members
            reference = self.save_reference("synset")
            default_condition = rd.boolean()
            conditions = {}
            for mode in ("included", "excluded"):
                references = [rd.u32() for _ in range(rd.count(minimum_bytes=4))]
                conditions[mode] = references
                for theme_ref in references:
                    if self.references.get(theme_ref) != "theme":
                        self.diagnostics[f"unresolved_{mode}_theme_ref"] += 1
            descriptor = rd.u32()
            if self.references.get(descriptor) != "concept_interface":
                self.diagnostics["unresolved_synset_descriptor_ref"] += 1
            member_refs = [rd.u32() for _ in range(rd.count(minimum_bytes=4))]
            members += len(member_refs)
            for member in member_refs:
                if self.references.get(member) != "concept_interface":
                    self.diagnostics["unresolved_synset_member_ref"] += 1
            return {"persistent_ref": reference, "default_condition": default_condition,
                    "included_theme_refs": conditions["included"], "excluded_theme_refs": conditions["excluded"],
                    "descriptor_ref": descriptor, "member_refs": member_refs}

        for index in range(count):
            self.record(synset, index)
        return {"records": count, "member_references": members}

    def run(self):
        if self.records is not None:
            self.records = {key: [] for key in ("semantic_rules", "themes", "synonymy")}
            for group in _BUCKETS:
                self.records[f"words_{group}"] = []
                self.records[f"phrases_{group}"] = []
        self.section("semantic_rules", self.rules)
        self.section("morphology", lambda: _morphology(self.reader))
        self.section("themes", self.themes)
        for group in _BUCKETS:
            self.section(f"words_{group}", lambda: self.vocabulary(phrases=False))
        for group in _BUCKETS:
            self.section(f"phrases_{group}", lambda: self.vocabulary(phrases=True))
        self.section("totals", self.totals)
        self.section("synonymy", self.synonymy)


def audit_vc(path):
    """Report physical section boundaries, not a semantic import or validity claim."""
    return _read_archive(path)[0]


def _read_archive(path, *, capture=False):
    file = Path(path)
    data = file.read_bytes()
    result = {**_inspect_header(file.name, data[:2]), "size": len(data), "sha256": sha256(data).hexdigest(),
              "audit_status": "unsupported_layout", "sections": []}
    if data[:2] not in (b"#\x04", b"#\x05"):
        return result, None
    reader = _Reader(data)
    audit = _Audit(reader, data[1], capture=capture)
    try:
        audit.run()
    except _Invalid as error:
        result.update(audit_status="incomplete", issue={"section": audit.current_section,
                                                        "offset": reader.pos, "reason": str(error)})
    else:
        result["audit_status"] = "layout_complete" if reader.remaining == 0 else "trailing_bytes"
    result.update(sections=audit.sections, diagnostics=dict(audit.diagnostics),
                  consumed_bytes=reader.pos, remaining_bytes=reader.remaining,
                  interpretation="32-bit little-endian Windows layout; text encoding not assumed")
    return result, audit.records
