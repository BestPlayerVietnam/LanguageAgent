"""Tokenizer checks only, no language model or prediction files."""
import os
from pathlib import Path
from .intervention import Fields,cases,ARMS,REVISIONS
from .inference import b,MODELS,digest


def inspect(case,fields,definition="формулировка",update="уточнение"):
    def revision(k,c="1"):
        return fields.revise(case,definition,c,k)["ids"]
    forward = revision("early")
    blind = revision("delayed")
    sizes = {len(revision(k)) for k in REVISIONS}
    if len(sizes)!=1 or len(forward)!=len(blind):
        raise ValueError("Unmatched editor prompts")
    for tag in "012":
        change = [(x,y) for x,y in zip(revision("early",tag),blind,strict=True) if x!=y]
        if change!=[(fields.single(tag),fields.hidden)] or revision("delayed",tag)!=blind:
            raise ValueError("Feedback channel mismatch")
    judges = {k:fields.judge(case,k,definition,"1",update,"0")["ids"] for k in ARMS}
    if len(set(map(len,judges.values())))!=1:
        raise ValueError("Position mismatch in final review")
    for pair in (("early","delayed","reread","fresh"),("early_hidden","delayed_hidden")):
        if len({tuple(judges[k]) for k in pair})!=1:
            raise ValueError("Judge can infer condition from identical messages")
    return len(forward),len(judges["early"])


def main():
    from transformers import AutoTokenizer
    # Template and field widths only depend on the target and the two witness lengths.
    results = {}
    for model in MODELS:
        tok = AutoTokenizer.from_pretrained(Path(os.environ["LA_MODELS"])/model,
                                   local_files_only=True,trust_remote_code=False)
        fields = Fields(tok)
        tasks = cases(model)
        mats = []
        for i,x in enumerate(tasks):
            a = fields.revise(x,"формулировка","1","early")["ids"]
            f = fields.revise(x,"формулировка","1","delayed")["ids"]
            if len(a)!=len(f) or sum(t!=u for t,u in zip(a,f,strict=True))!=1:
                raise ValueError("Different token positions")
            j = fields.judge(x,"early","формулировка","1","уточнение","0")["ids"]
            mats.append((len(a),len(j)))
        longest = max(range(len(tasks)),key=lambda i:mats[i][1])
        for i in {0,longest}:
            if inspect(tasks[i],fields)!=mats[i]:
                raise ValueError("Non-deterministic tokenization")
        results[model] = dict(targets=len(tasks),max_edited=max(x[0] for x in mats),
                            max_judge=mats[longest][1],positions=digest(mats))
        print(model,results[model],flush=True)
    b.save(Path("runs/term-team/p13-critic/position-checks.json"),
           dict(kind="tokenization_only",models=results))


if __name__=="__main__":
    main()
