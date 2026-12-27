"""Ancillary diagnostics decided after observing format counts, before scoring."""
import numpy as np
from . import score,policy
from .data import b,ROOT,KEY


def compare(rows,gold,metric,overflow=()):
    a = score.arrays(rows,gold)
    complete = np.array([r["usable"] and bool(r["notes"]) and r["id"] not in overflow for r in rows])
    complete_reader = np.array([bool(x["answers"]["notes"]) for x in rows])
    reachable = np.array([r["second"] is not None for r in rows])
    silent = np.array([not x["notes"] or x["id"] in overflow for x in rows])
    full = a["full"][metric]
    note = a["notes"][metric]
    # Attribution over all questions. Conditional comparisons are descriptive.
    by_set = {}
    for name,keep in (("completed",complete),("other",~complete),("missing_notes",silent&reachable)):
        by_set[name] = dict(n=int(keep.sum()),full=int(full[keep].sum()),notes=int(note[keep].sum()),
            difference_pp=float(100*(full[keep]-note[keep]).mean()) if keep.any() else None)
    if metric=="em":
        note_upper = np.where((silent|~complete_reader)&reachable,1.,note)
        by_set["lower_if_missing_notes_succeed_pp"] = float(100*(full-note_upper).mean())
    return by_set


def main():
    s = b.read(ROOT/"scores.json")
    key = b.read(KEY)
    extra = {}
    for m in b.MODELS:
        p = ROOT/m
        audit = b.read(p/"audit.json")
        if audit["answers"]!=s["sources"][m] or audit["answers"]!=b.sha(p/"answers.json"):
            raise ValueError("Source mismatch")
        rows = b.read(p/"answers.json")["predictions"]
        gold = [key[r["id"]] for r in rows]
        totals = audit["totals"]
        usage = s["usage"][m]
        over = p/"overflow.json"
        lengths = {}
        if over.exists():
            item = b.read(over)
            lengths = item["lengths"]
            ids = {x["id"] for x in rows if x["notes"] and x["answers"]["notes"]==x["answers"]["silent"]}
            if (item["answers"]!=audit["answers"] or not set(lengths)<=ids or
                any(n<=policy.SIZE for n in lengths.values())):
                raise ValueError("Invalid token overflow receipt")
        if (totals["active"]!=s["counts"][m]["retrieved"] or
            totals["matched"]!=s["counts"][m]["subsets"]["valid"]["n"] or
            totals.get("notes_missing",0)!=len(lengths)+sum(r["second"] is not None and not r["notes"] for r in rows) or
            totals["physical"]!=sum(o["logical"] for o in usage.values()) or
            totals.get("invalid",0)!=sum(o["invalid"] for o in usage.values())):
            raise ValueError("Unmatched note availability or call records")
        extra[m] = dict(audit=audit,overflow_lengths=sorted(lengths.values()),notes=compare(rows,gold,"em",lengths))
    out = dict(models=extra,scores=b.sha(ROOT/"scores.json"))
    b.save(ROOT/"diagnostics.json",out)
    return out


if __name__=="__main__":
    main()
