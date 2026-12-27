"""Extend the descriptive replay to the registered small-model mean, never promote it."""
import numpy as np
from experiments import term_v6_precheck as q
from experiments.term_v6 import bank as b, study

OUT = b.ROOT.parent/"p11-precheck-small"


def main():
    before = q.check()
    three = q.OUT
    first = b.read(three/"descriptive.json")
    if first["inputs"]!=before or b.read(three/"score-entry.json")["rows"]!=first["rows"]:
        raise ValueError("Unverified three-model replay")
    gemma = b.MODELS[3]
    if (gemma!=b.v2.GEMMA or q.redeploy.checked(gemma,"pilot") is None or
            b.read(q.redeploy.STATE)["verified"].get(gemma)!=b.sha(b.sealed(gemma,"pilot"))):
        raise ValueError("Wait for verified Gemma bank")
    # Change only the destination of the extra descriptive worker in this process.
    try:
        q.OUT = OUT
        _, sha = q.work(gemma)
    finally:
        q.OUT = three
    ids = q.IDS
    views,_,_,_,folds,gold = q.a.source.inputs("train")
    y = [gold[i] for i in ids]
    groups = [folds[i] for i in ids]
    weights = study.weights(groups)
    hashes = first["rows"]|{gemma:sha}
    scores,samples = {},{}
    for name in b.MODELS[:-1]:
        path = (OUT if name==gemma else three)/name/"rows.json"
        records = b.read(path)
        if b.sha(path)!=hashes[name] or [x["id"] for x in records]!=[views[i]["id"] for i in ids]:
            raise ValueError("Mismatched rows")
        scores[name],samples[name] = q.metrics(records,y,weights)
    if q.check()!=before:
        raise ValueError("Inputs changed")
    result = dict(scope="descriptive-only-before-large-control",rows=hashes,inputs=before,
                  gemma_tape=b.sha(b.sealed(gemma,"pilot")),documents=len(ids),blocks=len(set(groups)),
                  gold=sum(map(len,y)),draws=len(weights),models=scores,
                  primary=study.effects(samples,scores,study.PRIMARY),
                  secondary=study.effects(samples,scores,study.SECONDARY),
                  means={k:float(np.mean([m["scores"][k]["micro"] for m in scores.values()])) for k in study.KEYS})
    b.save(OUT/"descriptive.json",result)
    print("Preliminary only",b.sha(OUT/"descriptive.json"),flush=True)


if __name__=="__main__":
    main()
