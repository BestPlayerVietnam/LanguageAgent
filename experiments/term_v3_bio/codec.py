"""IOB2 transducer for the V3 languages. Never enumerate complete labelings."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
import json

from experiments.term_v3 import branches as b, memory, protocol as p


def positions(panel):
    return range(panel.spans[0][0], max(end for _, end in panel.spans))


@lru_cache(maxsize=256)
def grammar(panel, mode):
    """Emit one tag per word per column. A B commits to a catalog interval.

    Different endpoints can start with the same B. Determinization by label
    and suffix merging keep one path per serialized decision. Reach is the
    exclusive right edge of the union of changed intervals (-1 if none).
    """
    if mode not in (*b.MODES, "single"):
        raise ValueError("Unknown format")
    starts = defaultdict(list)
    for lo, hi in panel.spans:
        starts[lo].append(hi)
    pivot, target = panel.spans[panel.pivot]
    initial = frozenset({(0, 0, -1)})
    layers = [{initial: None}]
    for i in positions(panel):
        def possible(active):
            if active > i:
                return [("I", active, 0)]
            return [("O", 0, 0)] + [("B", hi, hi) for hi in starts[i]]

        layer, following = layers[-1], {}
        for node in layer:
            grouped = defaultdict(set)
            for x, y, reach in node:
                left = possible(x)
                choices = ((a, a) for a in left) if mode == "single" else product(left, possible(y))
                for (u, a, ax), (v, c, cy) in choices:
                    diff = ax != cy
                    r = reach
                    if mode in ("linked", "anchor"):
                        if i == pivot and (diff or r != -1) and not (diff and target in (ax, cy)):
                            continue
                        if i > pivot and r == -1 and diff:
                            continue
                        if diff and mode == "linked" and r != -1 and r <= i:
                            continue
                        if diff:
                            r = max(r, ax, cy) if mode == "linked" else 0
                    grouped[u if mode == "single" else u + v].add(
                        (a if a > i + 1 else 0, c if c > i + 1 else 0, r))
            layer[node] = {k: frozenset(grouped[k]) for k in sorted(grouped)}
            following.update(dict.fromkeys(layer[node].values()))
        layers.append(following)

    tails = dict.fromkeys(layers[-1], "q0")
    rules = ["q0 ::= " + json.dumps('"}')]
    for i, layer in reversed(list(zip(positions(panel), layers[:-1], strict=True))):
        merged, current = {}, {}
        for node, edges in layer.items():
            opts = tuple((w, tails[t]) for w, t in edges.items() if t in tails)
            if not opts:
                continue
            if opts not in merged:
                name = merged[opts] = f"q{len(rules)}"
                prefix = ("" if i == panel.spans[0][0] else " ") + f"{i+1} "
                rhs = " | ".join(json.dumps(prefix + w) + " " + t for w, t in opts)
                rules.append(name + " ::= " + rhs)
            current[node] = merged[opts]
        tails = current
    return 'root ::= ' + json.dumps('{"out":"') + ' ' + tails[initial] + '\n' + '\n'.join(rules) + '\n'


def decode(panel, raw, mode, order):
    """Independent parse of both columns followed by the frozen ID validator."""
    if order not in b.ORDERS or mode not in (*b.MODES, "single") or type(raw) is not str:
        raise ValueError("Invalid BIO request")
    words = positions(panel)
    parts = raw.split(" ")
    width = 1 if mode == "single" else 2
    if (len(parts) != 2 * len(words) or parts[::2] != [str(i+1) for i in words]
            or any(len(tag) != width or set(tag) - set("BIO") for tag in parts[1::2])):
        raise ValueError("Invalid BIO slots")
    result = {}
    for j, bit in enumerate(order):
        spans = []
        for i, tags in zip(words, parts[1::2], strict=True):
            tag = tags[j % width]
            if tag == "B":
                spans.append((i, i+1))
            elif tag == "I":
                if not spans or spans[-1][1] != i:
                    raise ValueError("Orphan I")
                spans[-1] = (spans[-1][0], i+1)
        result[bit] = frozenset(spans)
    b.validate(panel, result["N"], result["Y"], "free" if mode == "single" else mode)
    return result


LEGEND_ID = "Для каждого кандидата Y означает принять, N отклонить."
LEGEND_BIO = "B начало, I продолжение, O вне термина."
SINGLE = ("В out запиши по порядку номера и их решения через пробел.",
          "В out перечисли номера слов участка и их метки через пробел.")
DUAL = ("В out запиши по порядку номера и их пары символов через пробел.",
        "В out укажи по порядку номера слов участка и пары символов через пробел.")


@lru_cache(maxsize=256)
def source_grammar(panel, mode):
    return b.single_grammar(panel) if mode == "single" else b.grammar(panel, mode)


def convert(query, panel, mode):
    """Change only the output legend, slot description and EBNF. Preserve user bytes."""
    system, user = query["messages"]
    expected = source_grammar(panel, mode)
    if set(query) != {"messages", "grammar"} or query["grammar"] != expected:
        raise ValueError("Unexpected source grammar")
    text = system["content"]
    if not text.startswith(p.TASK + "\n" + p.GUIDE) or not text.endswith("\n" + memory.LEGEND):
        raise ValueError("Unexpected editor instructions")
    changes = [(LEGEND_ID, LEGEND_BIO), SINGLE if mode == "single" else DUAL]
    if mode != "single":
        changes.append(("Для каждого номера запиши", "Для каждого слова запиши"))
    for source, dest in changes:
        if text.count(source) != 1:
            raise ValueError("Unregistered prompt change")
        text = text.replace(source, dest)
    return dict(messages=[dict(system, content=text), dict(user)], grammar=grammar(panel, mode))
