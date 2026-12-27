"""Static evidence controls. Run only as a stand-alone process. All folds from train."""
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from unittest.mock import patch
from experiments.term_v4 import model
from experiments.term_v6_precheck import a,b,MODELS
from experiments import term_v7_challenge as search,term_v7_screen as screen,term_v7_rewrite as lang

ARMS = ("original","structure","presence","contrast")


@dataclass(frozen=True)
class Enriched(model.Item):
    observed: tuple = ()


def describe(tool):
    by_span = {s:{("presence",bool(z))} for s,z in tool.hits.items()}
    for (short,long),ans in search.scan(tool).items():
        for span,role in ((short,"inner"),(long,"outer")):
            by_span[span].add(("structure",role))
            by_span[span].add(("contrast",role,bool(ans.covered),bool(ans.residual)))
    return {s:tuple(sorted(info)) for s,info in by_span.items()}


def decorate(doc,view,corpus):
    groups = []
    for group in doc.groups:
        tags = describe(search.Challenge(corpus,view["tokens"],(u.span for u in group)))
        groups.append(tuple(Enriched(**vars(u),observed=tags[u.span]) for u in group))
    return model.Public(doc.uid,tuple(groups))


def run(name,corpus):
    views,inputs,_,refs,folds,y = a.source.paired(name,"train")
    data = [(decorate(doc,v,corpus),obs) for (doc,obs),v in zip(inputs,views,strict=True)]
    original = model.features
    report = {}
    for idx,arm in enumerate(ARMS):
        enabled = frozenset(ARMS[1:idx+1])
        def extended(item,variant):
            values = original(item,variant)
            for attr in item.observed:
                if attr[0] in enabled:
                    values[("reference",)+attr] = 1.
            return values
        # The registered V4 files stay byte-identical. Restore the function even on failure.
        predicted = {}
        with patch.object(model,"features",extended):
            for held in sorted(set(folds)):
                train = [(*data[i],y[i]) for i,f in enumerate(folds) if f!=held]
                fit = model.fit(train)
                for i,f in enumerate(folds):
                    if f!=held:
                        continue
                    if fit.train_ids!=tuple(refs[i]["train_ids"]) or refs[i]["fold"]!=held:
                        raise ValueError("Different exclusion blocks")
                    p = lang.replay(screen.prepare(*data[i],fit),())
                    if arm=="original" and sorted(map(list,p))!=sorted(refs[i]["pred"]["semantic/f1"]):
                        raise ValueError("Changed baseline")
                    predicted[i] = p
        r = screen.row(lang.count((predicted[i] for i in range(len(data))),y))
        report[arm] = dict(metrics=r,predictions=[sorted(predicted[i]) for i in range(len(data))])
        print(name,arm,round(r["f1"],4),flush=True)
    return report


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    coverage = b.read(search.ROOT.parent/"coverage.json")
    if coverage["source"]!="ius" or coverage["hashes"]!=search.FILES:
        raise ValueError("Changed evidence")
    corpus = search.Corpus(search.read("ius"))
    results = {m:run(m,corpus) for m in MODELS}
    values = {k:mean(d[k]["metrics"]["f1"] for d in results.values()) for k in ARMS}
    paths = (Path(__file__),Path(search.__file__),Path(model.__file__),Path(screen.__file__),
             Path(lang.__file__),a.source.source.ROOT/"train"/"scores.json",search.ROOT.parent/"coverage.json")
    out = dict(scope="exploratory_train",agent_calls=0,source="ius",results=results,means=values,
               sources={str(p):b.sha(p) for p in paths})
    b.save(search.ROOT.parent/"static.json",out)
    print(values,flush=True)


if __name__=="__main__":
    main()
