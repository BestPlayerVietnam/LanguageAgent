"""Replay ID first. Submit only the corresponding BIO editors, in the same order."""
from experiments.term_tools import DocumentTools
from experiments.term_v3 import memory, protocol, study
from experiments.term_v3.branches import Panel
from . import codec

ARMS = tuple(study.arms("pool"))
KEYS = tuple(study.key(*a) for a in ARMS)


def paired(view, groups, parent, raw, batch):
    """The model client only sees the BIO query map, never previous predictions."""
    uid = view["id"]
    mem = memory.build(uid, groups)
    if (uid != parent["id"] or parent["pool"] != "pool"
            or parent["shuffle"] != list(mem.permutation)
            or parent["changed_votes"] != mem.changed):
        raise ValueError("Upstream document or memory drift")
    mapping, pending, shared = {}, {}, set(parent["seeds"])
    panels = {}
    for i, (g, source) in enumerate(zip(groups, parent["groups"], strict=True)):
        spans = tuple((x.lo, x.hi) for x in g)
        if source["catalog"] != study.spans(spans):
            raise ValueError("Catalog changed")
        shared.add(source["plan"])
        for j in range(len(g)):
            panel = panels[i, j] = Panel(spans, j)
            for (_, _, mode, _), q in study.variants(view, panel, mem, j == source["pivot"]):
                ref = study.digest([uid, q])
                if raw[ref]["id"] != uid or any(raw[ref][k] != v for k, v in q.items()):
                    raise ValueError("Unexpected editor query")
                native = codec.convert(q, panel, mode)
                key = study.digest([uid, native])
                if mapping.setdefault(ref, key) != key:
                    raise ValueError("One ID query would have two BIO equivalents")
                pending[key] = native

    if len(mapping) != len(pending) or set(pending) & set(raw):
        raise ValueError("Non-bijective editor call map")
    responses = batch(uid, pending) if pending else {}
    if set(responses) != set(pending):
        raise ValueError("Incomplete BIO ledger")
    for ref, key in mapping.items():
        new = responses[key]
        if new["id"] != uid or any(new[k] != v for k, v in pending[key].items()):
            raise ValueError("Changed BIO prompt during replay")
        if new["prompt_tokens"] <= 0 or new["prompt_tokens"] != raw[ref]["prompt_tokens"]:
            raise ValueError("BIO and ID have different prompt lengths")
        if new["batch"] != raw[ref]["batch"] - raw[next(iter(mapping))]["batch"]:
            raise ValueError("Editor batch boundaries changed")

    def read_pair(panel, pair, cell, order):
        result = {}
        for bit in "NY":
            mode, _ = study.query_keys(cell, bit)
            ref = mapping[pair[bit]["ref"]]
            try:
                native = protocol._payload(responses[ref])
                selected = codec.decode(panel, native, mode, order)[bit]
                result[bit] = dict(ref=ref, value=study.spans(selected))
            except ValueError as exc:
                result[bit] = dict(ref=ref, error=str(exc))
        return result

    row = {k: parent[k] for k in ("id", "pool", "seeds", "shuffle", "changed_votes", "length_checks")}
    row.update(groups=[], pred={}, failed={}, calls=len(mapping), matched=len(mapping),
               editor_map=study.digest(list(mapping.items())))
    for i, g in enumerate(parent["groups"]):
        pivot = g["pivot"]
        table = {}
        if pivot is not None:
            if set(g["table"]) != set(KEYS):
                raise ValueError("ID arms differ")
            for key, (_, cell, order) in zip(KEYS, ARMS, strict=True):
                table[key] = read_pair(panels[i, pivot], g["table"][key], cell, order)
        alternatives = [{order: read_pair(panels[i, j], alt[order], "pre_linked", order)
                         for order in study.ORDERS} for j, alt in enumerate(g["alternatives"])]
        row["groups"].append(dict(catalog=g["catalog"], pivot=pivot, plan=g["plan"],
                                  table=table, alternatives=alternatives))
    # No factual selection until ALL editor alternatives are frozen.
    row["frozen"] = study.digest(row["groups"])
    predictions = {key: [] for key in KEYS}
    for group, original in zip(row["groups"], parent["groups"], strict=True):
        group["signals"] = original["signals"]
        shared.update(s["ref"] for s in group["signals"])
        for key, (_, cell, _) in zip(KEYS, ARMS, strict=True):
            if group["pivot"] is None:
                row["failed"][key] = "plan"
                continue
            signal = group["signals"][group["pivot"]]
            if cell != "blind" and "bit" not in signal:
                row["failed"][key] = "specialist"
                continue
            choice = group["table"][key]["N" if cell == "blind" else signal["bit"]]
            if "error" in choice:
                row["failed"][key] = choice["error"]
            else:
                predictions[key].extend(choice["value"])
    for k, v in predictions.items():
        if k not in row["failed"]:
            DocumentTools.from_public(view, v)
            row["pred"][k] = v
    if shared & set(mapping) or set(raw) != shared | set(mapping):
        raise ValueError("Unaccounted source request")
    return row, {**{k: raw[k] for k in shared}, **responses}
