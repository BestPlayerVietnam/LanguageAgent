"""Materialize all possible parts of speech and case values. No corpus labels."""
import json
from hashlib import sha256
from pathlib import Path
from importlib.metadata import version

BASE = Path("runs/term-team")
MORPH = BASE / "morph.json"


def main():
    import pymorphy2

    views = json.loads(Path("runs/ascend-boundaries/inputs/views.json").read_bytes())
    if not all(set(v) == {"id", "tokens"} for v in views):
        raise ValueError("Unexpected inputs")
    ana = pymorphy2.MorphAnalyzer()
    vocab = sorted({w for v in views for w in v["tokens"]})
    table = {}
    for w in vocab:
        forms = set()
        for reading in ana.parse(w):
            tag = reading.tag
            pos = tag.POS or str(tag).split(",")[0].split()[0]
            forms.add(pos + ("/" + tag.case if tag.case else ""))
        table[w] = "|".join(sorted(forms))
    data = dict(pymorphy=version("pymorphy2"), dictionaries=version("pymorphy2-dicts-ru"),
                revision=ana.dictionary.meta["source_revision"], forms=table)
    out = json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    BASE.mkdir(parents=True, exist_ok=True)
    if MORPH.exists():
        if MORPH.read_bytes() != out:
            raise ValueError("Existing morphology cache differs")
    else:
        with MORPH.open("xb") as f:
            f.write(out)
    print(len(vocab), len(out), sha256(out).hexdigest())


if __name__ == "__main__":
    main()
