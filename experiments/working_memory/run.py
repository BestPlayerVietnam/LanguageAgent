"""Frozen Ascend inference. All checkpoints are replayed before sealing a model."""
from pathlib import Path
import os
import sys
from . import data,policy
from .data import ROOT,QUESTIONS,b
from .policy import api,search
from experiments.term_v7 import launch

REG = ROOT/"registration.json"
QUEST_SHA = "324d8eb8c141dd74802b97c17501649a1c38df1cb5913246a4cb4e6ee1dc2c1f"
BLOCK = 72


def manifest():
    if not __debug__ or b.sha(QUESTIONS)!=QUEST_SHA or b.sha(data.ru.INPUT)!=data.INDEX_SHA:
        raise ValueError("Check memory inputs")
    paths = ["experiments/working_memory/"+s for s in ("__init__.py","data.py","policy.py","run.py")]
    paths += ["experiments/active_reading/"+s for s in ("search.py","russian_data.py")]
    paths += ["experiments/term_v7/"+s for s in ("inference.py","launch.py")]
    paths += ["docs/working-memory.md","experiments/ascend_gemma.py"]
    return dict(models=list(b.MODELS),scripts={p:b.sha(Path(p)) for p in paths},
                questions=QUEST_SHA,index=data.INDEX_SHA,engine=b.verify()["engine"],parent=b.sha(b.REG),
                arms=list(policy.ARMS),seed=42,temperature=0,thinking=False,max_tokens=api.GLOSS_LIMIT,
                batch=api.BATCH,block=BLOCK)


def checkpoint(start,stamp,actual):
    if actual["registration"]!=stamp["registration"]:
        raise ValueError("Mismatched block registration")
    return {"start":start,**stamp,**actual}


def check_registration(register=False):
    current = manifest()
    if register and not REG.exists():
        b.save(REG,current)
    original = b.read(REG)
    if current==original:
        return
    # The first two blocks were sealed under the initial manifest before
    # their metadata merge failed. Preserve their original parent identity.
    if b.sha(REG)!="cf562c7a57f469fcd53b7cf626dfb71fbd01b1c30507f7a2517e9de09c098031":
        raise ValueError("Unknown registration")
    key = "experiments/working_memory/run.py"
    previous = original["scripts"][key]
    original["scripts"][key] = current["scripts"][key]
    if current!=original:
        raise ValueError("Intervention or inputs changed")
    amendment = dict(parent=b.sha(REG),file=key,original=previous,
                     revised=current["scripts"][key],reason="duplicate registration in checkpoint merge")
    if amendment!=b.read(ROOT/"executor.json"):
        raise ValueError("Unregistered executor")


def one(path,rows,index,pool,tok,llm=None):
    tape = api.Tape(path/"tape",llm)
    result = policy.perform(rows,pool,index,tape,tok)
    result.update(registration=b.sha(REG),batches=api.digest(
        [b.sha(f) for f in sorted((path/"tape").glob("*.json.gz"))]))
    return result


def collect(name,tok,llm=None):
    check_registration()
    p = ROOT/name
    public = data.index()
    pool = public["pool"]
    index = search.Index(pool,public["forms"])
    rows = b.read(QUESTIONS)
    if len(rows)!=725 or len({r["id"] for r in rows})!=725:
        raise ValueError("Cohort mismatch")
    all_outputs,checks = [],[]
    for start in range(0,len(rows),BLOCK):
        part = p/"parts"/f"{start:04d}"
        batch = rows[start:start+BLOCK]
        if llm is not None and not (part/"checked.json").is_file():
            b.save(part/"result.json",one(part,batch,index,pool,tok,llm))
        actual = one(part,batch,index,pool,tok)
        if b.read(part/"result.json")!=actual:
            raise ValueError("Blocked checkpoint")
        stamp = dict(sha=b.sha(part/"result.json"),registration=b.sha(REG),count=len(batch))
        if llm is not None:
            b.save(part/"checked.json",stamp)
        if b.read(part/"checked.json")!=stamp:
            raise ValueError("Seal mismatch")
        all_outputs.extend(actual.pop("predictions"))
        checks.append(checkpoint(start,stamp,actual))
        print("replayed",name,len(all_outputs),"/",len(rows),"usable",actual["usable"],
              "retrieved",actual["received"],flush=True)
    return dict(model=name,registration=b.sha(REG),predictions=all_outputs,checks=checks)


def execute(name,devices):
    p = ROOT/name
    check_registration()
    if launch.finished(ROOT,name):
        raise ValueError("Complete or unregistered")
    llm,runtime = api.engine(name,devices)
    try:
        b.save(p/"runtime.json",dict(model=name,devices=devices,runtime=runtime,registration=b.sha(REG)))
        b.save(p/"answers.json",collect(name,llm.get_tokenizer(),llm))
        check_registration()
        b.save(p/"verified.json",dict(answers=b.sha(p/"answers.json"),runtime=b.sha(p/"runtime.json"),
                                      registration=b.sha(REG)))
        print("verified",name,flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__=="__main__" and sys.argv[1:2]==[b.v2.GEMMA]:
    os.environ["LA_GEMMA_BF16"]="1"
if __name__ in ("__main__","__mp_main__") and os.environ.get("LA_GEMMA_BF16")=="1":
    from experiments.ascend_gemma import GemmaFinder,MODULE,ATTN
    if MODULE in sys.modules or ATTN in sys.modules:
        raise RuntimeError("Late Gemma guard")
    sys.meta_path.insert(0,GemmaFinder())

if __name__=="__main__":
    if len(sys.argv)==1:
        check_registration(register=True)
        print("registered",b.sha(REG),flush=True)
        launch.queue(ROOT,"p17","experiments.working_memory.run")
    else:
        execute(sys.argv[1],list(map(int,sys.argv[2:])))
