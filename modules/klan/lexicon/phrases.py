"""Inspect and edit native KLAN phrase rows in a separate, staged snapshot."""

import os
from pathlib import Path
import tempfile

from .klan_adapter import _csv, _uint, snapshot_paths
from .model import LexiconError, object_fields


_BOM = b"\xef\xbb\xbf"


def _text(value, where, *, empty=False, component=False):
    if not isinstance(value, str) or (not empty and not value.strip()) or any(
        char in value for char in ("|\r\n\0," if component else "|\r\n\0")
    ):
        raise LexiconError(f"{where}: invalid phrase field")
    return value


def _type(value, where):
    if type(value) is not int or not 0 <= value <= 255:
        raise LexiconError(f"{where}: expected an integer concept type from 0 to 255")
    return value


def _key(fields):
    return fields[0], fields[2]


def _lines(data):
    if data.startswith(_BOM):
        data = data[len(_BOM):]
    lines = data.split(b"\n")
    return [line + b"\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def _fields(raw):
    return raw.removesuffix(b"\n").removesuffix(b"\r").decode("utf-8").split("|")


def _words(data):
    words = set()
    for number, raw in enumerate(_lines(data), 1):
        fields = _fields(raw)
        if fields == [""]:
            continue
        where = f".words:{number}"
        if not 2 <= len(fields) <= 8:
            raise LexiconError(f"{where}: wrong number of fields")
        name = _text(fields[0], where)
        key = name, _uint(fields[1], where, maximum=255)
        if key in words:
            raise LexiconError(f"{where}: duplicate word {key!r}")
        words.add(key)
    return words


def _phrase(fields, words, where):
    if len(fields) not in (3, 4, 5, 8):
        raise LexiconError(f"{where}: expected 3, 4, 5 or 8 fields")
    norm = _text(fields[0], where)
    rule = _text(fields[2], where, empty=True)
    tag = _uint(fields[1], where, maximum=255)
    names = _csv(fields[3]) if len(fields) >= 4 else []
    types = _csv(fields[4]) if len(fields) >= 5 else []
    if (names and len(fields) >= 5) or types:
        if len(names) != len(types):
            raise LexiconError(f"{where}: component types do not match component count")
    components = []
    for index, name in enumerate(names):
        _text(name, where, component=True)
        kind = _uint(types[index], where, maximum=255) if types else None
        if kind is not None and (name, kind) not in words:
            raise LexiconError(f"{where}: unknown typed component {name!r} ({kind})")
        components.append({"norm": name, "type": kind})
    result = {"norm": norm, "rule": rule, "type": tag, "components": components}
    if len(fields) == 8:
        result["count"] = _uint(fields[5], where)
        result["text_count"] = _uint(fields[6], where)
        stats = {}
        for row in _csv(fields[7]):
            values = row.split(":")
            if len(values) not in (2, 3):
                raise LexiconError(f"{where}: malformed topic statistics")
            theme, count, *documents = (_uint(value, where) for value in values)
            if str(theme) in stats or (documents and documents[0] > count):
                raise LexiconError(f"{where}: invalid or duplicate topic statistics")
            stats[str(theme)] = {"count": count}
            if documents:
                stats[str(theme)]["documents"] = documents[0]
        result["stats"] = stats
    return result


def _read_rows(data, words):
    rows, entries = [], {}
    for number, raw in enumerate(_lines(data), 1):
        fields = _fields(raw)
        if fields == [""]:
            rows.append((raw, None))
            continue
        where = f".phrases:{number}"
        _phrase(fields, words, where)
        key = _key(fields)
        if key in entries:
            raise LexiconError(f"{where}: duplicate phrase key {key!r}")
        entries[key] = len(rows)
        rows.append((raw, fields))
    return rows, entries


def list_phrases(prefix):
    paths = snapshot_paths(prefix)
    words = _words(paths["ordinary"].read_bytes())
    rows, _ = _read_rows(paths["phrases"].read_bytes(), words)
    return [_phrase(fields, words, ".phrases") for _, fields in rows if fields is not None]


def _selector(value, where):
    object_fields(value, ("norm", "rule"), (), where)
    return _text(value["norm"], where), _text(value["rule"], where, empty=True)


def _replace_fields(fields, values, where, *, add=False):
    allowed = ("norm", "rule", "type", "components")
    object_fields(values, ("norm", "rule") if add else (), allowed, where)
    if not values:
        raise LexiconError(f"{where}: empty update")
    fields = fields.copy()
    for name, index in (("norm", 0), ("rule", 2)):
        if name in values:
            fields[index] = _text(values[name], where, empty=name == "rule")
    if "type" in values:
        fields[1] = str(_type(values["type"], where))
    if "components" in values:
        if not isinstance(values["components"], list):
            raise LexiconError(f"{where}: components must be an array")
        names, types = [], []
        for component in values["components"]:
            object_fields(component, ("norm", "type"), (), where)
            names.append(_text(component["norm"], where, component=True))
            types.append(str(_type(component["type"], where)))
        if len(fields) == 8:
            fields[3:5] = [",".join(names), ",".join(types)]
        else:
            fields[3:] = [",".join(names), ",".join(types)] if names else [""]
    return fields


def _serialize(fields, ending):
    return "|".join(fields).encode("utf-8") + ending


def _apply(data, words, patch):
    if not isinstance(patch, list) or not patch:
        raise LexiconError("phrase patch must be a nonempty JSON array")
    rows, entries = _read_rows(data, words)
    newline = b"\r\n" if any(raw.endswith(b"\r\n") for raw, _ in rows) else b"\n"
    changes = []
    for number, operation in enumerate(patch, 1):
        where = f"operation {number}"
        object_fields(operation, ("op",), ("match", "phrase"), where)
        op = operation["op"]
        if op == "add":
            object_fields(operation, ("op", "phrase"), (), where)
            fields = _replace_fields(["", "0", "", ""], operation["phrase"], where, add=True)
            position = len(rows)
            old = None
        elif op in ("update", "remove"):
            required = ("op", "match", "phrase") if op == "update" else ("op", "match")
            object_fields(operation, required, (), where)
            old = _selector(operation["match"], where)
            if old not in entries:
                raise LexiconError(f"{where}: phrase {old!r} not found")
            position = entries.pop(old)
            if op == "remove":
                rows[position] = (b"", None)
                changes.append({"op": op, "match": list(old)})
                continue
            fields = _replace_fields(rows[position][1], operation["phrase"], where)
        else:
            raise LexiconError(f"{where}: expected add, update or remove")
        row = _phrase(fields, words, where)
        key = _key(fields)
        if key in entries:
            raise LexiconError(f"{where}: duplicate phrase key {key!r}")
        entries[key] = position
        if position == len(rows):
            last = next((index for index in range(len(rows) - 1, -1, -1) if rows[index][0]), None)
            if last is not None and not rows[last][0].endswith(b"\n"):
                raw, previous = rows[last]
                rows[last] = (raw + newline, previous)
            rows.append((_serialize(fields, newline), fields))
        else:
            raw = rows[position][0]
            ending = b"\r\n" if raw.endswith(b"\r\n") else b"\n" if raw.endswith(b"\n") else b""
            rows[position] = (_serialize(fields, ending), fields)
        changes.append({"op": op, "phrase": row, **({"match": list(old)} if old else {})})
    output = b"".join(raw for raw, _ in rows)
    if data.startswith(_BOM):
        output = _BOM + output
    return output, changes


def edit_snapshot(prefix, patch, destination):
    """Publish a new snapshot directory. Source members are always read-only."""
    paths = snapshot_paths(prefix)
    target = Path(destination).absolute()
    if os.path.lexists(target):
        raise LexiconError("destination directory already exists")
    snapshot = {}
    for key, path in paths.items():
        try:
            snapshot[key] = path.read_bytes()
        except FileNotFoundError:
            if key not in ("stop", "deleted"):
                raise
    snapshot["phrases"], changes = _apply(snapshot["phrases"], _words(snapshot["ordinary"]), patch)
    # Stage on the destination filesystem; a failed validation or write never publishes a snapshot.
    with tempfile.TemporaryDirectory(prefix=".klan-phrases-", dir=target.parent) as transient:
        staged = Path(transient) / "snapshot"
        staged.mkdir()
        for key, data in snapshot.items():
            with (staged / paths[key].name).open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        if os.path.lexists(target):
            raise LexiconError("destination directory already exists")
        staged.rename(target)
    return {"prefix": str(target / Path(prefix).name), "changes": changes}
