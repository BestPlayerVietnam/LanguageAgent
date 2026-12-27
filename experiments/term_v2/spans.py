"""Exact token/character round trips and equivalent constrained output languages."""
import json
from bisect import bisect_left
from dataclasses import dataclass

from experiments.ssda_upstream.candidates import (
    _merge_candidate_set_with_mentions, _mentions_to_candidate, _mention_payload,
)
from experiments.ssda_upstream.conflict import build_conflict_clusters
from experiments.ssda_upstream.schema import EntityTypeDef, SchemaDefinition
from experiments.ssda_upstream.types import Evidence, Mention, NERHypothesis, Span, span_overlap
from experiments.ssda_upstream.verifier import Verifier
from experiments.term_tools import DocumentTools

SCHEMA = SchemaDefinition([EntityTypeDef("TERM", "Научно-технический термин")])
CHECK = Verifier(None, None, use_llm=False)


@dataclass(frozen=True)
class Item:
    lo: int
    hi: int
    quote: str
    sources: str
    conflict: str


def catalog(view, first, second, klan):
    """Align the two hypotheses by identical offsets. Never fuse overlapping alternatives."""
    doc = DocumentTools.from_public(view, first)
    DocumentTools.from_public(view, second)
    text = " ".join(doc.tokens)
    pos = [0]
    for token in doc.tokens:
        pos.append(pos[-1] + len(token) + 1)
    names = ("A", "B", "K")
    groups = {}
    for key, values in zip(names, (first, second, klan), strict=True):
        groups[key] = set()
        for a, b in values:
            if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(doc.tokens):
                raise ValueError("Invalid source interval")
            groups[key].add((a, b))
    keys = sorted(set.union(*groups.values()))
    mentions = {}
    for i, (a, b) in enumerate(keys, 1):
        left, right = pos[a], pos[b] - 1
        quote = text[left:right]
        assert quote == " ".join(doc.tokens[a:b])
        mentions[a, b] = Mention(f"m{i}", Span(quote, left, right), "TERM", 0.0,
                                 [Evidence(quote, left, right)])
    hyp = {k: [mentions[t] for t in sorted(g)] for k, g in groups.items()}
    pool = _mentions_to_candidate(hyp["A"])
    _merge_candidate_set_with_mentions(pool, hyp["B"] + hyp["K"])
    index = {x: j for j, x in enumerate(pos)}
    merged = sorted((index[s.start], index[s.end+1]) for s in pool.spans.values())
    if merged != keys:
        raise ValueError("SSDA merge lost an alternative")
    keys = merged
    # The upstream verifier normally drops invalid evidence. Fail the audit instead.
    verified, report, _ = CHECK.verify_mentions(text, list(mentions.values()), SCHEMA)
    if len(verified) != len(keys) or report["pass_rate"] != 1.0:
        raise ValueError("Invalid SSDA candidate alignment")
    conflicts, trace = build_conflict_clusters(
        NERHypothesis(hyp["A"], "expert"), NERHypothesis(hyp["B"], "re"), iou_threshold=1.0)
    disagreements = {i for cluster in conflicts for i in cluster.span_ids}
    assert len(trace["alignment_pairs"]) == len(groups["A"] | groups["B"])
    items = []
    for a, b in keys:
        sources = "".join(k for k in names if (a, b) in groups[k])
        data = _mention_payload(mentions[a, b], sources)
        tag = "разные" if data["span_id"] in disagreements else ("оба" if "A" in sources else "нет")
        items.append(Item(a, b, data["text"], data["source"], tag))
    # Connected components of the interval intersection graph. Adjacent spans stay independent.
    panels = []
    rightmost = None
    for x in items:
        s = mentions[x.lo, x.hi].span
        if rightmost is None or not span_overlap(rightmost, s):
            panels.append([])
            rightmost = s
        elif s.end > rightmost.end:
            rightmost = s
        panels[-1].append(x)
    return panels


def slots(panel, fmt):
    if fmt == "id":
        return list(range(1, len(panel)+1))
    if fmt == "bio":
        return list(range(panel[0].lo+1, max(x.hi for x in panel)+1))
    raise ValueError(fmt)


def decisions(panel, fmt):
    """The same set of nonoverlapping subsets under both encodings, including the empty set.

    Each edge emits a fixed block of decisions and advances to an unprocessed suffix.
    Every skip remains possible. An accepted interval forces rejection of its overlaps.
    """
    ids = slots(panel, fmt)
    starts = [x.lo for x in panel]
    edges = []
    for i, ident in enumerate(ids):
        if fmt == "id":
            end = bisect_left(starts, panel[i].hi)
            opts = ["N", "Y" + "N"*(end-i-1)]
        else:
            opts = ["O"] + ["B" + "I"*(x.hi-x.lo-1) for x in panel if x.lo == ident-1]
        edges.append(opts)
    return ids, edges


def grammar(panel, fmt):
    ids, edges = decisions(panel, fmt)
    rules = ['root ::= ' + json.dumps('{"out":"') + ' q0']
    for i, opts in enumerate(edges):
        def expand(block):
            piece = " ".join(f"{ids[i+j]} {ch}" for j, ch in enumerate(block))
            return json.dumps((" " if i else "") + piece) + f" q{i+len(block)}"
        rules.append(f"q{i} ::= " + " | ".join(map(expand, opts)))
    rules.append(f"q{len(edges)} ::= " + json.dumps('"}'))
    return "\n".join(rules) + "\n"


def sequence(answer, ids, alphabet):
    parts = answer.split(" ")
    if parts[::2] != list(map(str, ids)) or len(parts) != 2*len(ids):
        raise ValueError("slot sequence")
    if any(len(x) != 1 or x not in alphabet for x in parts[1::2]):
        raise ValueError("label")
    return "".join(parts[1::2])


def decode(panel, fmt, answer):
    """Independent structural validator, no repair, no fallback."""
    ids = slots(panel, fmt)
    chars = sequence(answer, ids, "YN" if fmt == "id" else "BIO")
    if fmt == "id":
        spans = [(x.lo, x.hi) for x, val in zip(panel, chars) if val == "Y"]
    else:
        spans = []
        for j, val in enumerate(chars):
            t = ids[j]-1
            if val == "B":
                spans.append((t, t+1))
            elif val == "I":
                if not spans or spans[-1][1] != t:
                    raise ValueError("orphan I")
                spans[-1] = (spans[-1][0], t+1)
    if not set(spans) <= {(x.lo, x.hi) for x in panel}:
        raise ValueError("unavailable span")
    if any(x[1] > y[0] for x, y in zip(spans, spans[1:])):
        raise ValueError("overlap")
    return spans
