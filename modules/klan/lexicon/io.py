"""UTF-8 JSON I/O and atomic writes to explicit destinations."""

import json
import os
from pathlib import Path
import tempfile

from .model import Lexicon, LexiconError


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise LexiconError(f"JSON duplicate property {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise LexiconError(f"JSON invalid number {value}")


def parse_json(data):
    try:
        return json.loads(data, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    except json.JSONDecodeError as error:
        raise LexiconError(f"invalid JSON: {error}") from error


def read_json(path):
    return parse_json(Path(path).read_bytes())


def load_json(path):
    return Lexicon(read_json(path))


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_atomic(path, data):
    target = Path(path)
    with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, prefix=f".{target.name}.",
                                     suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
