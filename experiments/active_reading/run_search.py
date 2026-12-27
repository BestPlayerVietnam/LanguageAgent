"""Independent Russian replication. Queue only after the two slots are released."""
from pathlib import Path
import gzip
import json
import os
import sys
import time
from .russian_data import DEST,INPUT
from .search import api,perform
from experiments.term_v7 import launch

b = api.b
REG = DEST/"registration.json"
SHA = "ce9d781c13003c7b4b9029d5fc134239c2609c1eb532d59b52f9504d5ac551e4"


def manifest():
    if not __debug__ or b.sha(INPUT)!=SHA:
        raise ValueError("Check Russian index version")
    files = [Path("experiments/active_reading")/p for p in
             ("__init__.py","russian_data.py","search.py","run_search.py")]
    files += [Path("experiments/term_v7")/p for p in ("inference.py","launch.py")]
    files += [Path("docs/active-search.md"),Path("experiments/ascend_gemma.py")]
    return dict(models=list(b.MODELS),scripts={p.as_posix():b.sha(p) for p in files},
                inputs=SHA,engine=b.verify()["engine"],parent=b.sha(b.REG),seed=42,
                temperature=0,thinking=False,max_tokens=api.GLOSS_LIMIT,batch=api.BATCH)


def replay(name,tok,llm=None):
    if b.read(REG)!=manifest():
        raise ValueError("Registration mismatch")
    folder = DEST/name
    tape = api.Tape(folder/"tape",llm)
    result = perform(json.loads(gzip.decompress(INPUT.read_bytes())),tape,tok)
    result.update(registration=b.sha(REG),model=name,
                  batches=api.digest([b.sha(f) for f in sorted((folder/"tape").glob("*.json.gz"))]))
    return result


def execute(name,devices):
    p = DEST/name
    if b.read(REG)!=manifest() or launch.finished(DEST,name):
        raise ValueError("Already complete or unregistered")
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


def start():
    b.save(REG,manifest())
    print("registered",b.sha(REG),flush=True)
    prior = DEST.parent/"p15-read"/"state.json"
    while prior.exists():
        phase = b.read(prior)["phase"]
        if phase=="complete":
            break
        if phase=="blocked":
            raise RuntimeError("Prior queue blocked")
        launch.save_state(DEST/"state.json",dict(phase="waiting_read",pid=os.getpid(),
            updated=int(time.time()),finished=[],running={},failed={}))
        time.sleep(10)
    launch.queue(DEST,"p16","experiments.active_reading.run_search")


if __name__=="__main__" and sys.argv[1:2]==[b.v2.GEMMA]:
    os.environ["LA_GEMMA_BF16"]="1"
if __name__ in ("__main__","__mp_main__") and os.environ.get("LA_GEMMA_BF16")=="1":
    from experiments.ascend_gemma import GemmaFinder,MODULE,ATTN
    if MODULE in sys.modules or ATTN in sys.modules:
        raise RuntimeError("Late Gemma guard")
    sys.meta_path.insert(0,GemmaFinder())

if __name__=="__main__":
    if len(sys.argv)==1:
        start()
    else:
        execute(sys.argv[1],list(map(int,sys.argv[2:])))
