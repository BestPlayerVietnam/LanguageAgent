"""Post-hoc decision audit on the sealed pilot. No alternative policy is trained here."""
from collections import Counter
import math
from statistics import median
from experiments.term_v6_refit import (FOLDER, OUT, MODELS, IDS, study, fold_inputs, load,
                                       b, check, decode)
from experiments.term_v4.policy import Graph

CHANNELS = ("source","morph","width","bias","cvalue","reply","agreement","semantic")


def inspect_choice(graph, logits, mu, chosen, i):
    """Distinguish exclusion by marginal utility from exclusion by competing spans."""
    mass = math.fsum(mu)
    ratio = 2*math.fsum(mu[j] for j in chosen)/(mass+len(chosen))
    net = [2*v-ratio for v in mu]
    lo,hi = graph.spans[i]
    compatible = [j for j,(s,t) in enumerate(graph.spans) if t<=lo or s>=hi]
    pool = Graph([graph.spans[j] for j in compatible])
    forced = (i,)+tuple(compatible[j] for j in pool.best([net[k] for k in compatible]))
    gap = math.fsum(net[j] for j in chosen)-math.fsum(net[j] for j in forced)
    if gap < -1e-8:
        raise ValueError("Forced solution improved on the unconstrained optimum")
    overlaps = [graph.spans[j] for j in chosen if j!=i and j not in compatible]
    if i in chosen:
        why = "selected"
    elif net[i] < 0:
        why = "negative_utility"
    elif gap > 1e-8:
        why = "displaced"
    else:
        why = "tie"
    # Exact local potential vs global inclusion odds, with the other scores fixed.
    local = 1/(1+math.exp(-logits[i]))
    if mu[i]>local+1e-8:
        raise ValueError("Interval model inconsistency")
    return dict(p=mu[i],standalone=local,threshold=ratio/2,margin=net[i],logit=logits[i],
                competition_log_penalty=logits[i]-math.log(mu[i]/(1-mu[i])),
                forced_gap=gap,overlaps=overlaps,reason=why)


def scores(rep, weights):
    return [sum(v*weights.get(k,0.) for k,v in row.items()) for row in rep.features]


def impact(rep,weights,omit):
    """Diagnostic coefficient deletion across all intervals, with full renormalization."""
    reduced = {k:v for k,v in weights.items() if not omit(k)}
    return set(map(tuple,decode.predict(rep,reduced)["open/f1"]))


def audit_one(name):
    xs,sem,tables,folds,y,records = fold_inputs(name)
    details = []
    summary = Counter()
    sensitivity = {}
    conditions = {"as_run":lambda k:False, "without_new_indicator":lambda k:k==("source","new"),
                  "without_second_channel":lambda k:k[:2]==("reply",1) or k[0]=="agreement",
                  "without_morphology":lambda k:k[0]=="morph"}
    for i,rec in enumerate(records):
        coefs = load(name,folds,folds[i])
        replay = check(xs,sem,tables,records,i,coefs)
        state = replay["feedback"]
        graph = state.graph
        logits = scores(state,coefs)
        mu = graph.partition(logits)[1]
        chosen = decode.fractional(graph,mu,math.fsum(mu))
        catalog = set(xs[i].catalog)
        first = set(replay["first"].graph.spans)
        preplanned = set(replay["fixed"].graph.spans)-first
        seconds = set(graph.spans)-first
        gold = y[i]
        variants = {k:impact(state,coefs,omit) for k,omit in conditions.items()}
        if variants["as_run"]!={graph.spans[j] for j in chosen}:
            raise ValueError("Unexpected final output")
        for arm,pred in variants.items():
            sensitivity.setdefault(arm,Counter()).update(tp=len(pred&gold),fp=len(pred-gold),
                    gold=len(gold),second_tp=len(pred&gold&seconds),second_fp=len((pred&seconds)-gold),
                    outside_tp=len((pred&gold)-catalog),outside_fp=len(pred-gold-catalog))
        summary.update(second=len(seconds),second_gold=len(seconds&gold),
                       fixed_only_gold=len((preplanned-seconds)&gold),
                       shared_gold=len(preplanned&seconds&gold),feedback_only_gold=len((seconds-preplanned)&gold),
                       first=len(first-catalog),
                       first_gold=len((first-catalog)&gold))
        order = rec["queries"]["feedback"]["order"]
        fixed = rec["queries"]["fixed"]["order"]
        n = len(rec["plan"])
        for span in sorted(seconds&gold):
            j = graph.spans.index(span)
            row = state.features[j]
            if ("source","new") not in row or ("agreement",) in row:
                raise ValueError("Wrong provenance")
            contrib = {k:sum(v*coefs.get(f,0.) for f,v in row.items() if f[0]==k)
                       for k in CHANNELS}
            if not math.isclose(sum(contrib.values()),logits[j],abs_tol=1e-8):
                raise ValueError("Incomplete potential decomposition")
            reads = []
            for t,(side,pos) in enumerate(order[n:]):
                ans = tables[i][side][pos-1][0]
                if not ans or study.route.span(side,pos,ans)!=span:
                    continue
                s,k = order[t]
                z = tables[i][s][k-1][0]
                reads.append(dict(first=[s,k,z],second=[side,pos,ans],changed=order[n+t]!=fixed[n+t],
                                  fallback=not z,returned=bool(z and ans==k)))
            if not reads or any(r["returned"] for r in reads):
                raise ValueError("Incorrect second-only reconstruction")
            case = inspect_choice(graph,logits,mu,chosen,j)
            details.append(dict(model=name,doc=rec["id"],index=IDS[i],fold=folds[i],span=span,
                                reads=reads,components=contrib,seen_by_fixed=span in preplanned,
                                selected_in=[k for k,v in variants.items() if span in v],**case))
    return dict(model=name,counts=summary,details=details,coefficient_checks=sensitivity)


def main():
    report = b.read(OUT/"descriptive.json")
    models = [audit_one(name) for name in MODELS]
    decisions = [d for m in models for d in m["details"]]
    if len(decisions)!=16 or any("as_run" in d["selected_in"] for d in decisions):
        raise ValueError("Does not reproduce the target cohort")
    aggregate = {}
    for model in models:
        for key,c in model["coefficient_checks"].items():
            aggregate.setdefault(key,Counter()).update(c)
    for key,c in aggregate.items():
        c["mean_f1"] = 100*sum(2*t["tp"]/(t["tp"]+t["fp"]+t["gold"])
             for t in (m["coefficient_checks"][key] for m in models))/len(models)
    if not math.isclose(aggregate["as_run"]["mean_f1"],report["means"][study.A]):
        raise ValueError("Pilot score mismatch")
    stats = {k:[min(v),median(v),max(v)] for k in ("p","threshold","standalone","logit","forced_gap")
             for v in [[d[k] for d in decisions]]}
    result = dict(source=b.sha(OUT/"descriptive.json"),models=models,stats=stats,
                  reasons=Counter(x["reason"] for x in decisions),diagnostics=aggregate)
    b.save(FOLDER/"veto-paired.json",result)
    print(result["reasons"],stats,aggregate)


if __name__=="__main__":
    main()
