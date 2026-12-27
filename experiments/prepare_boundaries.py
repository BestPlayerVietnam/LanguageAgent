"""Make and verify the train-only, label-free inputs for the Ascend pilot."""
import json
import os
from pathlib import Path

from experiments.ascend_boundaries import CACHE_SHA, ROOT, VIEW_SHA, write
from experiments.boundaries import digest
from experiments.term_tools import DocumentTools
from languageagent.corpus import split


REFERENCE = "057bc4d8345bd6c7a0ca9904085817295e4cda05be294a94f55dbdab76a7bcb7"


def main():
    docs = split(Path("data"), "train", "ner")
    views = [{"id": d["id"], "tokens": d["tokens"]} for d in docs]
    assert len(views) == len({v["id"] for v in views}) == 79
    assert digest(views) == VIEW_SHA
    signatures = {}
    cache = {}
    for view in views:
        uid = view["id"]
        tool = DocumentTools.from_public(view, [(0, len(view["tokens"]))])
        out = tool.klan([0], os.environ["LANGUAGEAGENT_KLAN"])
        assert out["audit"]["lemmatizer"] == "pymorphy2"
        spans = out["rows"][0]["phrases"]
        signatures[uid] = digest([view, spans, out["audit"]["unaligned"]])
        cache[uid] = {"spans": spans, "audit": out["audit"]}
    assert digest(signatures) == REFERENCE and digest(cache) == CACHE_SHA
    for name, obj in (("views", views), ("klan", cache)):
        path = ROOT / "inputs" / (name + ".json")
        if path.exists():
            assert digest(json.loads(path.read_bytes())) == digest(obj)
        else:
            write(path, obj)
        print(name, digest(obj))
    print("verified", len(views), REFERENCE)


if __name__ == "__main__":
    main()
