"""Blind critic validation with two contrastive contexts per Russian noun."""
import argparse
from pathlib import Path
import time
from . import inference as api
from .data import PUBLIC,ROOT
from .inference import b,MODELS,digest

SHA = "8292e9efa4feb12d06275a22ed06ed91559372a1d69cc0beffd69b30d8e7cc93"
REG = ROOT/"registration.json"
PATHS = ("data.py","inference.py","critic.py","score.py","launch.py")


def manifest():
    if b.sha(PUBLIC)!=SHA or not __debug__:
        raise ValueError("Unexpected validation inputs")
    p = Path(__file__).parent
    return dict(models=list(MODELS),inputs=SHA,parent=b.sha(b.REG),engine=b.read(b.REG)["engine"],
                scripts={s:b.sha(p/s) for s in PATHS},plan=b.sha(Path("docs/term-v7-critic.md")),
                batch=api.BATCH,seed=42,temperature=0,thinking=False)


def checked():
    if manifest()!=b.read(REG):
        raise ValueError("Changed registration")


def answer(q,r):
    return r["text"] if api.valid(q,r) else "invalid"


def evaluate(rows,tape):
    keys = list(dict.fromkeys(r["first"] for r in rows))
    definitions = [api.gloss(x) for x in keys]
    writer = tape.request("definition",definitions)
    mapping = {x:answer(q,r) for x,q,r in zip(keys,definitions,writer,strict=True)}
    usable = [r for r in rows if mapping[r["first"]]!="invalid"]
    queries = [api.critique(mapping[r["first"]],r["second"]) for r in usable]
    replies = tape.request("critic",queries)
    decisions = {r["id"]:answer(q,a) for r,q,a in zip(usable,queries,replies,strict=True)}
    base = [api.direct(r["first"],r["second"]) for r in rows]
    direct = tape.request("control",base)
    tape.finish()
    return dict(predictions=[dict(id=r["id"],gloss=decisions.get(r["id"],"invalid"),
                      direct=answer(q,a)) for r,q,a in zip(rows,base,direct,strict=True)],
                counts=dict(definitions=len(writer),invalid=sum(v=="invalid" for v in mapping.values()),
                            critic=len(queries),control=len(base)),
                evidence=digest(mapping),
                usage={k:dict(calls=len(v),tokens=sum(len(item["ids"]) for item in v),
                            prompt=sum(len(item["prompt"]) for item in v))
                       for k,v in (("writer",writer),("gloss",replies),("direct",direct))})


def replay(name,llm=None):
    checked()
    path = ROOT/name
    tape = api.Tape(path/"tape",llm)
    result = evaluate(b.read(PUBLIC),tape)
    result.update(registration=b.sha(REG),model=name,
                  batches=digest([b.sha(f) for f in sorted((path/"tape").glob("*.json.gz"))]))
    return result


def seal(name):
    checked()
    p = ROOT/name
    if b.read(p/"answers.json")!=replay(name):
        raise ValueError("Blind replay mismatch")
    b.save(p/"verified.json",dict(answers=b.sha(p/"answers.json"),runtime=b.sha(p/"runtime.json"),
                                  registration=b.sha(REG)))


def work(name,chips):
    checked()
    p = ROOT/name
    if (p/"verified.json").exists():
        raise ValueError("Already sealed")
    llm,runtime = api.engine(name,chips)
    try:
        b.save(p/"runtime.json",dict(model=name,devices=chips,runtime=runtime,registration=b.sha(REG)))
        b.save(p/"answers.json",replay(name,llm))
        seal(name)
        print("verified",name,flush=True)
    finally:
        if hasattr(llm.llm_engine,"shutdown"):
            llm.llm_engine.shutdown()


if __name__=="__main__":
    args = argparse.ArgumentParser()
    args.add_argument("model",choices=MODELS)
    args.add_argument("devices",nargs="+",type=int)
    cli = args.parse_args()
    work(cli.model,cli.devices)
