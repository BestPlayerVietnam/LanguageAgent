"""Two flat mention sets coupled by a single yes/no observation.

The compiler operates on token offsets alone. The validator uses a separate
graph traversal, not the grammar's left-to-right connectivity state.
"""
import json
from bisect import bisect_left
from dataclasses import dataclass
from itertools import product


Span = tuple[int, int]
MODES = ("free", "anchor", "linked")
ORDERS = ("NY", "YN")
PAIRS = tuple(map("".join, product("NY", repeat=2)))


@dataclass(frozen=True)
class Panel:
    spans: tuple[Span, ...]
    pivot: int  # zero based index in the sorted catalog

    def __post_init__(self):
        if (type(self.pivot) is not int or not 0 <= self.pivot < len(self.spans)
                or tuple(sorted(set(self.spans))) != self.spans):
            raise ValueError("Invalid pivot or catalog order")
        end = None
        for a, b in self.spans:
            if type(a) is not int or type(b) is not int or not 0 <= a < b:
                raise ValueError("Invalid half-open interval")
            if end is not None and a >= end:
                raise ValueError("Disconnected catalog")
            end = b if end is None else max(b, end)


def components(spans):
    """Partition changed intervals by overlap, including isolated vertices."""
    left = set(spans)
    while left:
        seed = min(left)
        left.remove(seed)
        found = {seed}
        stack = [seed]
        while stack:
            a, b = stack.pop()
            neighbors = {x for x in left if x[0] < b and a < x[1]}
            left -= neighbors
            found |= neighbors
            stack.extend(neighbors)
        yield frozenset(found)


def validate(panel, no, yes, mode):
    if mode not in MODES:
        raise ValueError("Unknown coupling")
    for choice in (no, yes):
        seq = sorted(choice)
        if not choice <= set(panel.spans) or any(
                x[1] > y[0] for x, y in zip(seq, seq[1:])):
            raise ValueError("Invalid individual labeling")
    delta = no ^ yes
    if not delta or mode == "free":
        return
    if panel.spans[panel.pivot] not in delta:
        raise ValueError("Unrelated change without pivot")
    if mode == "linked" and len(list(components(delta))) != 1:
        raise ValueError("Disconnected changes")


def decode(panel, answer, mode, order):
    """Validate a complete paired payload. Never repair malformed decisions."""
    if order not in ORDERS or type(answer) is not str:
        raise ValueError("Unknown order or response type")
    parts = answer.split(" ")
    if (parts[::2] != list(map(str, range(1, len(panel.spans) + 1)))
            or len(parts) != 2 * len(panel.spans)
            or any(t not in PAIRS for t in parts[1::2])):
        raise ValueError("Invalid decision slots")
    choices = {
        signal: frozenset(span for span, pair in zip(panel.spans, parts[1::2], strict=True)
                          if pair[i] == "Y")
        for i, signal in enumerate(order)
    }
    validate(panel, choices["N"], choices["Y"], mode)
    return choices


def single_grammar(panel):
    return _compile(panel, "free", single=True)


def grammar(panel, mode):
    return _compile(panel, mode, single=False)


def _compile(panel, mode, *, single):
    """Compile the full admissible pair language into an acyclic EBNF.

    At position i, a,b are the first indices still eligible in each column.
    r = -1 before any difference. For linked pairs, r is the first index
    unable to extend the current component (0 once that point has passed).
    In anchor mode only whether a difference has occurred is relevant.
    """
    if mode not in MODES:
        raise ValueError("Unknown coupling")
    starts = [a for a, _ in panel.spans]
    jumps = [bisect_left(starts, b) for _, b in panel.spans]
    n = len(starts)
    alternatives = ("NN", "YY") if single else PAIRS
    initial = (0, 0, -1)
    layers = [{initial: None}]
    for i, jump in enumerate(jumps):
        layer = layers[-1]
        following = {}
        for a, b, r in layer:
            edges = {}
            for pair in alternatives:
                x, y = pair
                if (x == "Y" and i < a) or (y == "Y" and i < b):
                    continue
                different = x != y
                if mode != "free":
                    if i == panel.pivot and not different and r != -1:
                        continue
                    if i > panel.pivot and different and r == -1:
                        continue
                if different and mode == "linked" and r != -1 and i >= r:
                    continue
                reach = r
                if different and mode != "free":
                    reach = max(r, jump) if mode == "linked" else 0
                def expire(j):
                    return 0 if 0 <= j <= i + 1 else j
                state = (expire(jump if x == "Y" else a),
                         expire(jump if y == "Y" else b), expire(reach))
                edges[x if single else pair] = state
                following[state] = None
            layer[a, b, r] = edges
        layers.append(following)

    # Remove dead ends. Share suffixes with exactly the same transitions.
    suffixes = {state: "q0" for state in layers[-1]}
    rules = ["q0 ::= " + json.dumps('"}')]
    for i in reversed(range(n)):
        names, current = {}, {}
        for state, edges in layers[i].items():
            opts = tuple((w, suffixes[target]) for w, target in edges.items()
                         if target in suffixes)
            if not opts:
                continue
            if opts not in names:
                name = names[opts] = f"q{len(rules)}"
                prefix = (" " if i else "") + str(i + 1) + " "
                body = " | ".join(json.dumps(prefix + w) + " " + v for w, v in opts)
                rules.append(name + " ::= " + body)
            current[state] = names[opts]
        suffixes = current
    root = 'root ::= ' + json.dumps('{"out":"') + ' ' + suffixes[initial]
    return "\n".join([root, *rules]) + "\n"


def split_effect(panel, left, right):
    """Separate the pivot component from every other independent change.

    Return hybrid labelings indexed by which response supplies the pivot
    component and which supplies the rest. 0 = left, 1 = right. Analysis
    only. This never changes the recorded prediction.
    """
    validate(panel, left, right, "free")
    delta = left ^ right
    pivot = panel.spans[panel.pivot]
    primary = next((part for part in components(delta) if pivot in part), frozenset())
    return {(0, 0): left, (1, 0): left ^ primary,
            (0, 1): right ^ primary, (1, 1): right}
