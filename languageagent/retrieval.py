"""Fixed BM25 implementation plus the optional ALLabel stage-one reference routine."""

import runpy
from functools import lru_cache
from pathlib import Path

import bm25s

from .corpus import digest

ALLABEL = (
    Path(__file__).resolve().parents[1]
    / "modules"
    / "allabel"
    / "1_diversity_sampling_by_core_set.py"
)
SOURCE_SHA = "95f85c5cdda31f06e9833aaed404ebf2e0ed62e4ed3f27106d3268aac0377b70"


@lru_cache(maxsize=1)
def diversity_routines():
    # This pinned script only defines functions and imports json. Do not run its CLI.
    if digest(ALLABEL.read_bytes().replace(b"\r\n", b"\n")) != SOURCE_SHA:
        raise ValueError("Unexpected ALLabel source")
    module = runpy.run_path(str(ALLABEL), run_name="allabel_stage_one")
    return module["first_similary_top_rank"], module["compute_range"]


def index(docs, k1=1.2, b=0.75):
    if not docs or any(not d["tokens"] for d in docs):
        raise ValueError("Empty BM25 input")
    engine = bm25s.BM25(method="lucene", k1=k1, b=b, dtype="float64")
    engine.index(
        [[s.casefold() for s in d["tokens"]] for d in docs], show_progress=False
    )
    return engine


def bm25(tokens, documents, k1=1.2, b=0.75):
    """Retain the original normalization and deterministic tie order."""
    retriever = index(documents, k1, b)
    scores = retriever.get_scores([t.casefold() for t in tokens]) * (k1 + 1)
    return sorted(
        zip(documents, map(float, scores), strict=True),
        key=lambda x: (-x[1], x[0]["id"]),
    )


def diverse_pool(documents, size):
    """The reference core-set phase starts with three records. No evaluation labels."""
    if not 3 <= size <= len(documents):
        raise ValueError("ALLabel pool requires 3 or more independent training records")
    initial, extend = diversity_routines()
    retriever = index(documents)
    ranks = []
    for i, doc in enumerate(documents):
        scores = retriever.get_scores([s.casefold() for s in doc["tokens"]])
        order = sorted(
            (j for j in range(len(scores)) if j != i), key=lambda j: (-scores[j], j)
        )
        # The author procedure excludes the final element from the seed mean.
        ranks.append(
            {
                "paragraph_index": i,
                "rank": [
                    {"paragraph_index": j, "similarity": float(scores[j])}
                    for j in [*order, i]
                ],
            }
        )
    ids = extend(initial(ranks, 3), size, ranks)
    if len(set(ids)) != size or any(i < 0 or i >= len(documents) for i in ids):
        raise ValueError("Invalid ALLabel output")
    return [documents[i] for i in ids]
