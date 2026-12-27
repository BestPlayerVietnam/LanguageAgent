"""V3 on immutable V1 drafts. One document at a time, no access to labels."""
from collections import defaultdict

from experiments.term_tools import DocumentTools
from experiments.term_v2.protocol import digest, prepare
from . import memory, protocol as p
from .branches import MODES, ORDERS, Panel, decode

FULL = ("short", "real")
BASE = ("blind", "direct", "pre_linked")
MORE = ("pre_free", "pre_anchor", "post_free", "post_anchor", "post_linked")


def cells(level):
    if level in memory.SCOPE:
        return ("pre_linked",)
    return BASE + MORE if level in FULL else BASE


def arms(pool):
    levels = memory.LEVELS + memory.SCOPE if pool == "pool" else ("short",)
    return [(level, cell, order) for level in levels for cell in cells(level)
            for order in ORDERS]


def key(level, cell, order):
    return f"{level}/{cell}/{order}"


def query_keys(cell, bit):
    if cell == "blind":
        return "single", "?"
    if cell == "direct":
        return "single", bit
    phase, method = cell.split("_")
    return method, "?" if phase == "pre" else bit


def variants(view, panel, mem, is_choice=True, pool="pool"):
    """Controls for every pivot use that pivot's own short blind plan."""
    blocks = (mem.scoped(panel.spans) if is_choice and pool == "pool"
              else {"short": mem.blocks["short"]})
    for order in ORDERS:
        queries = p.editors(view, panel, order)
        for level, block in blocks.items():
            allowed = cells(level) if is_choice else ("pre_linked",)
            tags = {query_keys(c, b) for c in allowed for b in "NY"}
            for mode, shown in sorted(tags):
                q = memory.insert(queries[mode, shown], block)
                yield (level, order, mode, shown), q


def spans(values):
    return [list(s) for s in sorted(values)]


def execute(view, cache, get, batch, *, pool="pool"):
    DocumentTools.from_public(view, [])
    if pool not in ("pool", "no_klan") or any("\n" in t for t in view["tokens"]):
        raise ValueError("Invalid input or catalog")
    seeds, grids = prepare(view, cache, get)
    if grids is None:
        raise ValueError("Required upstream drafts are invalid")
    return run_groups(view, grids[pool], batch, seeds, pool=pool)


def run_groups(view, groups, batch, seeds=(), *, pool="pool"):
    """Barrier order: plan, freeze editor outputs, then request specialist bits."""
    DocumentTools.from_public(view, [])
    uid = view["id"]
    mem = memory.build(uid, groups)
    row = dict(id=uid, seeds=list(seeds), pool=pool, groups=[], failed={}, pred={},
               shuffle=list(mem.permutation), changed_votes=mem.changed, length_checks=0)
    records = {}

    def send(items):
        pending, refs = {}, {}
        for tag, query in items:
            ref = digest([uid, query])
            refs[tag] = ref
            if ref not in records:
                pending[ref] = query
        if pending:
            answers = batch(uid, pending)
            if set(answers) != set(pending):
                raise ValueError("Missing or orphan model responses")
            for ref, q in pending.items():
                r = answers[ref]
                if r["id"] != uid or any(r[k] != v for k, v in q.items()):
                    raise ValueError("Raw replay payload mismatch")
                if type(r["prompt_tokens"]) is not int or r["prompt_tokens"] <= 0:
                    raise ValueError("Missing runtime length")
            records.update(answers)
        return refs

    grids = [tuple((item.lo, item.hi) for item in g) for g in groups]
    plans = send((i, p.coordinator(view, g)) for i, g in enumerate(grids))
    pivots, panels = {}, {}
    for i, g in enumerate(grids):
        try:
            pivots[i] = p.plan(g, records[plans[i]]).pivot
        except ValueError:
            pivots[i] = None
        for j in range(len(g)):
            panels[i, j] = Panel(g, j)
    submitted = send(((i, j, *tag), q) for (i, j), panel in panels.items()
                     for tag, q in variants(view, panel, mem, j == pivots[i], pool))

    # Check every matched variant, including post counterfactuals, before
    # observing any specialist decision. Never adjust text after inference.
    lengths = defaultdict(dict)
    for (i, j, level, order, mode, shown), ref in submitted.items():
        lengths[i, j, order, mode, shown][level] = records[ref]["prompt_tokens"]
    for (i, j, order, mode, shown), sizes in lengths.items():
        if pool == "pool" and j == pivots[i] and (mode == "single" or
                                                 (mode == "linked" and shown == "?")):
            expected = memory.LEVELS + (memory.SCOPE if mode == "linked" else ())
            if set(sizes) != set(expected) or sizes["short"] >= sizes["real"]:
                raise ValueError("Missing matched memory control")
        long = {v for k, v in sizes.items() if k != "short"}
        if len(long) > 1:
            raise ValueError(f"Unmatched prompt token counts: {sizes}")
        if len(sizes) > 2:
            row["length_checks"] += 1

    def answer(i, j, level, cell, order, signal):
        method, shown = query_keys(cell, signal)
        ref = submitted[i, j, level, order, method, shown]
        r = records[ref]
        try:
            raw = p._payload(r)
            panel = panels[i, j]
            result = (p._single(panel, raw) if method == "single" else
                      decode(panel, raw, method, order)[signal])
            return dict(ref=ref, value=spans(result))
        except ValueError as exc:
            return dict(ref=ref, error=str(exc))

    all_arms = arms(pool)
    keys = [key(*a) for a in all_arms]
    for i, g in enumerate(grids):
        pivot = pivots[i]
        table = {}
        if pivot is not None:
            table = {key(*a): {b: answer(i, pivot, *a, b) for b in "NY"} for a in all_arms}
        alternatives = [{order: {b: answer(i, j, "short", "pre_linked", order, b)
                                 for b in "NY"} for order in ORDERS} for j in range(len(g))]
        row["groups"].append(dict(catalog=spans(g), pivot=pivot, plan=plans[i],
                                  table=table, alternatives=alternatives))

    row["frozen"] = digest(row["groups"])
    refs = send((ij, p.specialist(view, panel)) for ij, panel in panels.items())
    predicted = {a: [] for a in keys}
    for i, group in enumerate(row["groups"]):
        signals = []
        for j in range(len(grids[i])):
            ref = refs[i, j]
            try:
                bit = p._payload(records[ref])
                if bit not in ("N", "Y"):
                    raise ValueError("Invalid specialist bit")
                signals.append(dict(ref=ref, bit=bit))
            except ValueError as exc:
                signals.append(dict(ref=ref, error=str(exc)))
        group["signals"] = signals
        for level, cell, order in all_arms:
            a = key(level, cell, order)
            if pivots[i] is None:
                row["failed"][a] = "plan"
                continue
            signal = signals[pivots[i]]
            if "bit" not in signal and cell != "blind":
                row["failed"][a] = "specialist"
                continue
            chosen = group["table"][a]["N" if cell == "blind" else signal["bit"]]
            if "error" in chosen:
                row["failed"][a] = chosen["error"]
            else:
                predicted[a].extend(chosen["value"])
    for a in keys:
        if a not in row["failed"]:
            DocumentTools.from_public(view, predicted[a])
            row["pred"][a] = predicted[a]
    row["calls"] = len(records)
    return row
