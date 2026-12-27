"""Document-local working memory, never shared across examples or roles."""
import random
from dataclasses import dataclass

from experiments.term_v2.protocol import digest

LEVELS = ("short", "pad", "mask", "shuffle", "a", "b", "real")
SCOPE = ("local", "outside")
LEGEND = (
    "В таблице памяти после границ идут два признака включения в черновики "
    "терминолога и лингвиста. 1 — включено, 0 — отсутствует, 2 — скрыто. "
    "Нулевые границы означают пустую строку. Подсказки могут быть ошибочны."
)


@dataclass(frozen=True)
class Memory:
    blocks: dict
    permutation: tuple
    changed: int
    spans: tuple

    def scoped(self, group):
        """2 x 2 visibility of votes inside and outside the current component."""
        selected = frozenset(group)
        if not selected or not selected.issubset(self.spans):
            raise ValueError("Group outside the memory table")
        real = self.blocks["real"].splitlines()
        mask = self.blocks["mask"].splitlines()
        scoped = {level: [] for level in SCOPE}
        for span, visible, hidden in zip(self.spans, real, mask, strict=True):
            scoped["local"].append(visible if span in selected else hidden)
            scoped["outside"].append(hidden if span in selected else visible)
        return {**self.blocks, **{k: "\n".join(rows) for k, rows in scoped.items()}}


def build(uid, groups):
    """Keep both votes together, including their joint frequencies."""
    items = [item for group in groups for item in group]
    spans = [(x.lo, x.hi) for x in items]
    if spans != sorted(set(spans)):
        raise ValueError("Unordered or duplicated catalog")
    if any(not x.sources or not set(x.sources) <= set("ABK") for x in items):
        raise ValueError("Unknown draft source")
    votes = [(int("A" in x.sources), int("B" in x.sources)) for x in items]
    order = list(range(len(items)))
    random.Random(digest([42, uid, "v3-votes", spans])).shuffle(order)
    alternatives = [votes[i] for i in order]
    blocks = {k: [] for k in LEVELS}
    for (lo, hi), (a, b), other in zip(spans, votes, alternatives, strict=True):
        address = f"{lo+1}-{hi}"
        blank = "0"*len(str(lo+1)) + "-" + "0"*len(str(hi))
        for key, pair in (("pad", (2, 2)), ("mask", (2, 2)), ("shuffle", other),
                          ("a", (a, 2)), ("b", (2, b)), ("real", (a, b))):
            blocks[key].append(f"{blank if key == 'pad' else address} {pair[0]} {pair[1]}")
    return Memory({k: "\n".join(rows) for k, rows in blocks.items()}, tuple(order),
                  sum(x != y for x, y in zip(votes, alternatives, strict=True)), tuple(spans))


def insert(query, block):
    """Fixed placement, after the document and before the candidates and bit."""
    system, user = query["messages"]
    text, tail = user["content"].split("\n", 1)
    return dict(query, messages=[
        dict(system, content=system["content"] + "\n" + LEGEND),
        dict(user, content=text + "\nПамять\n" + block + "\nКандидаты\n" + tail),
    ])
