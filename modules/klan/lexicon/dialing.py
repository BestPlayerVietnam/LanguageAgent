"""Inspect and extend the exact native CP1251 Dialing model shipped with KLAN."""

import os
from pathlib import Path
import re
import tempfile

from .model import LexiconError, object_fields


_FORM = re.compile(r"%([\w-]*)\*(\w{2})(?:\*([\w-]+))?")
_LEMMA = re.compile(r"^-*(['\w-]+|#)\s+([0-9]+)\s+[0-9]+\s+[0-9]+\s+.*$")
_STEM = re.compile(r"(?!-)(?:['\w-]+|#)")


def _number(value, size, where):
    if type(value) is not int or not 0 <= value < size:
        raise LexiconError(f"{where}: expected a zero-based index from 0 to {size - 1}")
    return value


def _stem(value):
    if not isinstance(value, str) or not _STEM.fullmatch(value) or value.upper() != value:
        raise LexiconError("stem must use the native uppercase spelling or # for the empty stem")
    value.encode("cp1251")
    return value


def _grammar(data):
    codes = {}
    for line in data.decode("cp1251").splitlines():
        fields = line.split("//", 1)[0].split()
        if not fields:
            continue
        if len(fields) not in (3, 4) or len(fields[0]) != 2 or fields[0] in codes:
            raise LexiconError("invalid or duplicate Dialing grammar code")
        codes[fields[0]] = {
            "pos": fields[2],
            "tags": [tag for tag in fields[3].split(",") if tag] if len(fields) == 4 else [],
        }
    return codes


def _blocks(data):
    lines = data.splitlines(keepends=True)
    blocks = []
    cursor = 0
    for name in ("paradigms", "accents", "sessions", "prefixes", "lemmas"):
        if cursor == len(lines) or not re.fullmatch(rb"[0-9]{1,10}", lines[cursor].strip()):
            raise LexiconError(f"invalid MRD block length: {name}")
        count = int(lines[cursor].strip())
        end = cursor + 1 + count
        if end > len(lines) or count > 2**31 - 1:
            raise LexiconError(f"truncated or oversized MRD block: {name}")
        blocks.append((lines[cursor], lines[cursor + 1:end]))
        cursor = end
    if any(line.strip() for line in lines[cursor:]):
        raise LexiconError("unexpected data after MRD lemma block")
    return blocks, lines[cursor:]


def _forms(row, codes):
    forms = []
    for suffix, code, prefix in _FORM.findall(row.decode("cp1251")):
        if code not in codes:
            raise LexiconError(f"MRD form refers to unknown grammar code {code!r}")
        forms.append({"prefix": prefix, "suffix": suffix, "ancode": code, **codes[code]})
    if not forms:
        raise LexiconError("MRD paradigm contains no recognized forms")
    return forms


class DialingModel:
    def __init__(self, source):
        self.grammar_data = (Path(source) / "rgramtab.tab").read_bytes()
        self.codes = _grammar(self.grammar_data)
        self.blocks, self.tail = _blocks((Path(source) / "rmorphs.mrd").read_bytes())
        self.paradigms = self.blocks[0][1]
        self.lemmas = self.blocks[4][1]

    def _lemma_key(self, row):
        match = _LEMMA.fullmatch(row.decode("cp1251").strip())
        if not match:
            raise LexiconError("invalid native MRD lemma row")
        stem, index = match.groups()
        return stem, _number(int(index), len(self.paradigms), "paradigm")

    def inspect(self, index, stem=None):
        _number(index, len(self.paradigms), "paradigm")
        forms = _forms(self.paradigms[index], self.codes)
        result = {"paradigm": index, "forms": forms, "paradigm_count": len(self.paradigms),
                  "lemma_count": len(self.lemmas)}
        if stem is not None:
            _stem(stem)
            for form in forms:
                base = ("" if stem == "#" else stem) + form["suffix"]
                form["surface"] = form["prefix"] + base
                form["native_lookup"] = base
            result["template_lemmas"] = [
                i for i, row in enumerate(self.lemmas) if self._lemma_key(row) == (stem, index)
            ]
        return result

    def extend(self, edits):
        object_fields(edits, ("lemmas",), ("paradigms",), "Dialing patch")
        paradigms, lemmas = edits.get("paradigms", []), edits["lemmas"]
        if not isinstance(paradigms, list) or not isinstance(lemmas, list) or not (paradigms or lemmas):
            raise LexiconError("expected paradigm and lemma arrays with at least one addition")
        newline = b"\r\n" if self.blocks[0][0].endswith(b"\r\n") else b"\n"
        added_models = []
        for model in paradigms:
            object_fields(model, ("index", "forms"), (), "new paradigm")
            index = len(self.paradigms) + len(added_models)
            if type(model["index"]) is not int or model["index"] != index:
                raise LexiconError(f"next appended paradigm index is {index}")
            forms = model["forms"]
            if not isinstance(forms, list) or not forms:
                raise LexiconError("a paradigm requires at least one form")
            specs = []
            for form in forms:
                object_fields(form, ("suffix", "ancode"), (), "new form")
                suffix, code = form["suffix"], form["ancode"]
                if (not isinstance(suffix, str) or not re.fullmatch(r"[\w-]*", suffix)
                        or suffix.upper() != suffix):
                    raise LexiconError("suffix must use the native uppercase spelling")
                if not isinstance(code, str) or code not in self.codes:
                    raise LexiconError(f"unknown grammar code {code!r}")
                spec = f"%{suffix}*{code}"
                if spec in specs:
                    raise LexiconError(f"duplicate form {spec!r}")
                specs.append(spec)
            added_models.append("".join(specs).encode("cp1251") + newline)
        all_models = self.paradigms + added_models
        keys = {self._lemma_key(row) for row in self.lemmas} if lemmas else set()
        added_rows, report = [], []
        for item in lemmas:
            object_fields(item, ("stem", "paradigm", "template_lemma"), (), "new lemma")
            stem = _stem(item["stem"])
            index = _number(item["paradigm"], len(all_models), "paradigm")
            template = _number(item["template_lemma"], len(self.lemmas), "template lemma")
            key = stem, index
            if key in keys:
                raise LexiconError(f"duplicate lemma key {key!r}")
            forms = _forms(all_models[index], self.codes)
            if any(form["prefix"] for form in forms):
                raise LexiconError("the current native analyzer does not consume form prefixes")
            if stem == "#" and any(not form["suffix"] for form in forms):
                raise LexiconError("a generated word form cannot be empty")
            # The active KLAN reader consumes stem and paradigm. Retain the original
            # template's accent, session and remaining metadata as explicit source data.
            metadata = self.lemmas[template].rstrip(b"\r\n").split(maxsplit=2)[2]
            added_rows.append(f"{stem} {index} ".encode("cp1251") + metadata + newline)
            keys.add(key)
            base = "" if stem == "#" else stem
            report.append({"lemma_index": len(self.lemmas) + len(added_rows) - 1,
                           "stem": stem, "paradigm": index, "normal_form": base + forms[0]["suffix"]})

        result = []
        for block, (header, contents) in enumerate(self.blocks):
            additions = added_models if block == 0 else added_rows if block == 4 else []
            if additions:
                count = len(contents) + len(additions)
                if count > 2**31 - 1:
                    raise LexiconError("oversized edited MRD block")
                header = re.sub(rb"[0-9]{1,10}", str(count).encode("ascii"), header, count=1)
            result.append(header)
            result.extend(contents)
            if additions and contents and not contents[-1].endswith((b"\r", b"\n")):
                result.append(newline)
            result.extend(additions)
        return b"".join(result + self.tail), {"new_paradigms": list(range(len(self.paradigms), len(all_models))),
                                              "new_lemmas": report}


def publish_dialing(source, edits, destination):
    target = Path(destination).absolute()
    if os.path.lexists(target):
        raise LexiconError("destination directory already exists")
    model = DialingModel(source)
    mrd, result = model.extend(edits)
    with tempfile.TemporaryDirectory(prefix=".klan-dialing-", dir=target.parent) as folder:
        staged = Path(folder) / "dictionary"
        staged.mkdir()
        for name, raw in (("rmorphs.mrd", mrd), ("rgramtab.tab", model.grammar_data)):
            with (staged / name).open("wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        if os.path.lexists(target):
            raise LexiconError("destination directory already exists")
        staged.rename(target)
    return {"dictionary": str(target), **result}
