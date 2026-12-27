"""Isolated input-dependent grammar probe. Never imported by the paired study."""

from copy import deepcopy
from functools import cache

from languageagent.term_format import SPAN_PATTERN


def _choice(lo, hi):
    if lo == hi:
        return str(lo)
    return "(" + "|".join(map(str, range(lo, hi + 1))) + ")"


def _rectangles(lo, hi):
    """Partition lo <= start < end <= hi by the first split separating the ends."""
    if lo == hi:
        return
    mid = (lo + hi) // 2
    yield _choice(lo, mid) + "," + _choice(mid + 1, hi)
    yield from _rectangles(lo, mid)
    yield from _rectangles(mid + 1, hi)


@cache
def span_pattern(length):
    """Accept all valid spans, preserving order, overlap, nesting and multiplicity."""
    if type(length) is not int or length < 0:
        raise ValueError("Expected a nonnegative token count")
    if not length:
        return r"^\[\]$"
    alternatives = "|".join(_rectangles(0, length))
    pair = rf"\[({alternatives})\]"
    return rf"^\[({pair}(,{pair})*)?\]$"


def constrained_copy(body, view):
    """The only varying API field is the pattern. Do not pass labels or candidates."""
    if set(view) != {"tokens", "id"} or not isinstance(view["tokens"], list):
        raise ValueError("Supply a public token view")
    result = deepcopy(body)
    form = result["response_format"]["json_schema"]
    field = form["schema"]["properties"]["items"]
    if form["name"] != "term_spans" or field != {
        "type": "string",
        "pattern": SPAN_PATTERN,
    }:
        raise ValueError("Expected the unmodified compact span interface")
    field["pattern"] = span_pattern(len(view["tokens"]))
    return result
