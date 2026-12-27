"""Can a joint lexical check reveal new information beyond all single counts?"""
from collections import Counter
from itertools import combinations
from experiments import term_v7_challenge as search
from experiments.term_v6_precheck import a,b,MODELS


def unresolved(tool,short,x,y):
    """Necessary, never sufficient, conditions for a new overlap count."""
    container = (min(x[0],y[0]),max(x[1],y[1]))
    if container in tool.spans:
        # x and y overlap at short. Both hold at a slot iff their union does.
        shift_hits = tool.slots[short][container]
        if tool.slots[short][x]&tool.slots[short][y]!=shift_hits:
            raise ValueError("Inconsistent containment geometry")
        return False
    n = len(tool.hits[short])
    i,j = (len(tool.slots[short][s]) for s in (x,y))
    return max(0,i+j-n)<min(i,j)


def audit(tool):
    total = Counter()
    for short,longs in tool.menu():
        for x,y in combinations(longs,2):
            A,B = tool.slots[short][x],tool.slots[short][y]
            # After the first reply, adding one more envelope gives a known residual size.
            first = tool.test(search.Claim(short,(x,)))
            second = tool.test(search.Claim(short,(x,y)))
            predicted = first.residual-dict(first.remaining)[y]
            if second.residual!=predicted:
                raise ValueError("Residual count cannot be reconstructed")
            uncertain = unresolved(tool,short,x,y)
            total.update(pairs=1,unknown=int(uncertain),
                         partial=int(uncertain and bool(A&B) and bool(A-B) and bool(B-A)),
                         nonempty=int(uncertain and bool(A&B)))
    return total


def screen(name,corpus):
    views,data,_,rows,_,gold = a.source.paired(name,"train")
    total = Counter()
    for v,(doc,_),r,g in zip(views,data,rows,gold,strict=True):
        pred = set(map(tuple,r["pred"]["semantic/f1"]))
        for group in doc.groups:
            tool = search.Challenge(corpus,v["tokens"],(u.span for u in group))
            flags = audit(tool)
            total.update(flags)
            # Does the same inner phrase exist outside all listed expansions in
            # at least two different reference texts? Structural eligibility only.
            eligible = {s for s,opts in tool.menu()
                        if tool.test(search.Claim(s,opts)).residual_documents>=2}
            total.update(witness_groups=int(bool(eligible)),
                         witness_errors=int(bool(eligible and (pred^g)&tool.spans)),
                         witness_true_inner=len(eligible&g),
                         witness_intervals=len(eligible))
            total.update(groups=1,with_pairs=int(flags["pairs"]>0),
                         unresolved_groups=int(flags["unknown"]>0),
                         partial_groups=int(flags["partial"]>0),
                         error_groups=int(bool((pred^g)&tool.spans) and flags["unknown"]>0))
    return total


if __name__=="__main__":
    ref = search.Corpus(search.read("ius"))
    results = {m:screen(m,ref) for m in MODELS}
    b.save(search.ROOT.parent/"witnesses.json",dict(models=results,source=search.FILES["ius"]))
    print(results)
