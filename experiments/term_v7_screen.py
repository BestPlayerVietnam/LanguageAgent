"""Train-only transfer check of symbolic edits. No new generation and no score gate."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from experiments.term_v6_precheck import a, b, MODELS
from experiments.term_v4 import model, study
from experiments import term_v7_rewrite as lang

DEST = Path("runs/term-team/p12-screen")
TURNS = 2


def split(folds,held):
    other = sorted(set(folds)-{held})
    if held not in folds or len(other)<3:
        raise ValueError("Missing or insufficient blocks")
    return tuple(tuple(i for i,f in enumerate(folds) if f in group)
                 for group in (other[::3],other[1::3],other[2::3],[held]))


def prepare(doc, answers, fit):
    """Reuse only S (all candidates), never a B reply or a V6 address."""
    plans,ratio = study.solve(fit.problems(doc,answers.semantic),(None,)*len(doc.groups))
    pair,used = study.select(doc,study.commit(doc.uid,plans,ratio),None)
    base = frozenset(map(tuple,pair["f1"]))
    bits = iter(answers.semantic)
    panels = []
    for group in doc.groups:
        spans = tuple(i.span for i in group)
        tags = tuple(lang.attributes(i,next(bits)) for i in group)
        panels.append(lang.Panel(spans,tags,base.intersection(spans)))
    if used or lang.replay(panels,())!=base:
        raise ValueError("Non-equivalent starting point")
    return tuple(panels)


def atomic(batch):
    return (lang.Edit("pass"),)+tuple(lang.Edit(op,(k,)) for op in ("drop","write")
                                      for k in sorted(lang.vocabulary(batch)))


def greedy(batch, space, turns):
    """Exact maximization over all one-literal edits at each step. No candidate pruning."""
    code = ()
    for _ in range(turns):
        winner = max(space,key=lambda edit:lang.outcomes(batch,code+(edit,)).f1())
        code += (winner,)
    return code


def row(counts):
    return {**asdict(counts),"f1":float(100*counts.f1())}


def screen(name):
    _,data,_,refs,folds,gold = a.source.paired(name,"train")
    if len(data)!=79 or len(folds)!=79 or len(gold)!=79:
        raise ValueError("Unexpected scope")
    totals = {}
    detail = {}
    print("screen",name,flush=True)
    for held in sorted(set(folds)):
        cal,probe,rank,target = split(folds,held)
        fit = model.fit([(*data[i],gold[i]) for i in cal])
        def batch(index):
            return [(prepare(*data[i],fit),gold[i]) for i in index]
        support = batch(probe)
        selection = batch(rank)
        actions = atomic(support)
        edits = greedy(support,actions,TURNS)
        locked,trace = lang.freeze(edits,selection)
        programs = {"base":(),"single":edits[:1],"two":edits,"ranked":locked}
        evaluation = batch(target)
        results = {key:lang.outcomes(evaluation,p) for key,p in programs.items()}
        # An unattainable hindsight diagnostic, calculated after locking all deployable outputs.
        results["hindsight_single"] = max((lang.outcomes(evaluation,(op,)) for op in actions),
                                         key=lambda c:c.f1())
        for i in target:
            r = refs[i]
            if str(r["fold"])!=str(held) or set(r["train_ids"])!={
                    d.uid for (d,_),f in zip(data,folds,strict=True) if f!=held}:
                raise ValueError("Different exclusion blocks in V4 control")
        results["v4_all_other_blocks"] = lang.count(
            (set(map(tuple,refs[i]["pred"]["semantic/f1"])) for i in target),
            (gold[i] for i in target))
        for key,c in results.items():
            totals.setdefault(key,Counter()).update(asdict(c))
        detail[held] = dict(cal=cal,support=probe,rank=rank,target=target,
                            edits=[asdict(e) for e in edits],locked=len(locked),n_actions=len(actions),
                            support_scores=[row(lang.outcomes(support,edits[:n])) for n in range(TURNS+1)],
                            ranking_scores=list(map(row,trace)),counts={k:row(v) for k,v in results.items()})
    return dict(model=name,folds=detail,scores={k:row(lang.Counts(**v)) for k,v in totals.items()})


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    models = [screen(name) for name in MODELS]
    values = {k:mean(d["scores"][k]["f1"] for d in models) for k in models[0]["scores"]}
    out = dict(scope="exploratory_train",agent_calls=0,models=models,means=values,
               sources={str(p):b.sha(p) for p in (Path(__file__),Path(lang.__file__),
                        a.source.source.ROOT/"train"/"scores.json")})
    b.save(DEST/"atomic.json",out)
    print(values,flush=True)


if __name__=="__main__":
    main()
