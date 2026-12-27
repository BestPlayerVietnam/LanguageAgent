"""Frozen Ascend pilot. This worker has no access to the evaluation key."""
from pathlib import Path
import gzip
import json
import os
import sys
from .data import ROOT,PUBLIC,b
from .policy import api,read_all
from experiments.term_v7 import launch

REG = ROOT/"registration.json"
SHA = "dec03f2da5cb608a162d37b10db03df3c5c3743e8a65c8ac52e3ee7c55ded70c"


def manifest():
    if not __debug__ or b.sha(PUBLIC)!=SHA:
        raise ValueError("Check input version")
    files = [Path("experiments/active_reading")/p for p in
             ("__init__.py","data.py","policy.py","run.py")]
    files += [Path("experiments/term_v7")/p for p in ("inference.py","launch.py")]
    files += [Path("docs/active-reading.md"),Path("experiments/ascend_gemma.py")]
    return dict(models=list(b.MODELS),scripts={p.as_posix():b.sha(p) for p in files},
                inputs=SHA,engine=b.verify()["engine"],parent=b.sha(b.REG),seed=42,
                temperature=0,thinking=False,max_tokens=api.GLOSS_LIMIT,batch=api.BATCH)


def replay(name,tok,llm=None):
    if b.read(REG)!=manifest():
        raise ValueError("Registration mismatch")
    folder = ROOT/name
    tape = api.Tape(folder/"tape",llm)
    result = read_all(json.loads(gzip.decompress(PUBLIC.read_bytes())),tape,tok)
    result.update(registration=b.sha(REG),model=name,
                  batches=api.digest([b.sha(f) for f in sorted((folder/"tape").glob("*.json.gz"))]))
    return result


def execute(name,devices):
    p = ROOT/name
    if b.read(REG)!=manifest() or launch.finished(ROOT,name):
        raise ValueError("Unregistered or completed")
    llm,runtime = api.engine(name,devices)
    try:
        b.save(p/"runtime.json",dict(model=name,devices=devices,runtime=runtime,registration=b.sha(REG)))
        tok = llm.get_tokenizer()
        b.save(p/"answers.json",replay(name,tok,llm))
        if replay(name,tok)!=b.read(p/"answers.json"):
            raise ValueError("Replay mismatch")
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
        b.save(REG,manifest())
        print("registered",b.sha(REG),flush=True)
        launch.queue(ROOT,"p15","experiments.active_reading.run")
    else:
        execute(sys.argv[1],list(map(int,sys.argv[2:])))
