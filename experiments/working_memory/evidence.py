"""Post-hoc transitions by evidence quality. No selection policy, no model calls."""
from collections import Counter
import numpy as np
from . import score
from .data import ROOT,KEY,b,ru

SMALL = b.MODELS[:-1]
CONTRASTS = (("full","direct"),("full","retry"),("full","unlabelled"),
             ("unlabelled","retry"),("goal","retry"))


def transition(r,y,arm):
    answer = r["answers"][arm]
    if score.evaluate(answer,y["answer"])[0]:
        return "correct"
    if ru.wordlist(answer)==ru.wordlist(y["bridge"]):
        return "bridge"
    return "other"


def conditional(effects,found,blocks,draws=50000):
    """Question-cluster bootstrap, equal model weights inside each stratum."""
    if effects.shape[:2]!=found.shape or effects.shape[0]!=len(blocks) or draws%500:
        raise ValueError("Mismatched strata")
    def pool(x):
        m = x.reshape(len(x),-1)
        grouped = np.zeros((max(blocks)+1,m.shape[1]))
        np.add.at(grouped,blocks,m)
        return grouped
    # Avoid integer-to-bool assignment when forming the two complementary masks.
    membership = np.stack([found,~found],axis=-1).astype(float)
    names = ("pair","other","difference")
    num = pool(effects[:,:,None,:]*membership[:,:,:,None])
    den = pool(membership)
    def compute(weights):
        counts = (weights@den).reshape(len(weights),found.shape[1],2,1)
        if not counts.all():
            raise ValueError("Empty stratum")
        totals = (weights@num).reshape(len(weights),found.shape[1],2,effects.shape[2])
        means = (totals/counts).mean(axis=1)
        return 100*np.stack([means[:,0],means[:,1],means[:,0]-means[:,1]],axis=1)
    point = compute(np.ones((1,len(num))))[0]
    rng = np.random.default_rng(42)
    reps = []
    for _ in range(draws//500):
        take = rng.integers(len(num),size=(500,len(num)))
        weights = np.zeros((500,len(num)))
        np.add.at(weights,(np.arange(500)[:,None],take),1.)
        reps.append(compute(weights))
    ci = np.quantile(np.concatenate(reps),[.025,.975],axis=0)
    return {f"{a}-{b0}":{name:[point[j,k].item(),*ci[:,j,k].tolist()] for j,name in enumerate(names)}
            for k,(a,b0) in enumerate(CONTRASTS)}


def main():
    s = b.read(ROOT/"scores.json")
    key = b.read(KEY)
    qs = b.read(score.QUESTIONS)
    gold = [key[q["id"]] for q in qs]
    blocks = score.component_ids([y["pair"] for y in gold])
    obs,found,transitions = [],[],{}
    for m in b.MODELS:
        p = ROOT/m/"answers.json"
        if b.sha(p)!=s["sources"][m]:
            raise ValueError("Evidence source")
        rows = b.read(p)["predictions"]
        if [r["id"] for r in rows]!=[q["id"] for q in qs]:
            raise ValueError("Reordered inputs")
        c = Counter(transition(r,y,"direct")+"-"+transition(r,y,"full")
                    for r,y in zip(rows,gold,strict=True))
        transitions[m] = dict(c)
        if m in SMALL:
            f = score.arrays(rows,gold)
            obs.append(np.stack([f[a]["em"]-f[b0]["em"] for a,b0 in CONTRASTS],axis=-1))
            found.append([set((r["first"],r["second"]))==set(y["pair"])
                          for r,y in zip(rows,gold,strict=True)])
    est = conditional(np.stack(obs,axis=1),np.asarray(found).T,blocks)
    report = dict(contrasts=est,transitions=transitions,scores=b.sha(ROOT/"scores.json"))
    b.save(ROOT/"evidence.json",report)
    return report


if __name__=="__main__":
    print(main()["contrasts"])
