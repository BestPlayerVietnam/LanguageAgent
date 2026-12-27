"""V6 bank worker. Use distinct logical chips, caches and launch logs."""
import os
import re
import sys
import subprocess as sp
from pathlib import Path
from . import bank as b


def idle_chips(info):
    ids = {int(i) for i in re.findall(r'\|\s*[01]\s+(\d+)\s*\|\s*[\da-fA-F]+:[\da-fA-F]+:',info)}
    if ids!=set(range(16)) or 'Process memory' not in info:
        raise ValueError('Unknown Ascend inventory')
    free = {int(i) for i in re.findall(r'No running processes found in NPU\s+(\d+)\s*\|',info)}
    taken = set()
    for line in info.split('Process memory')[-1].splitlines():
        if line.startswith('|') and 'No running processes' not in line:
            m = re.match(r'\|\s*(\d+)\s+([01])\s*\|\s*\d+\s*\|',line)
            if not m:
                raise ValueError('Unknown process line')
            taken.add(2*int(m[1])+int(m[2]))
    if (free|{i//2 for i in taken})!=set(range(8)):
        raise ValueError('Incomplete device listing')
    return ids-taken


def available(name,chips):
    # The earlier queue binds the other chip first. Never share a logical device.
    avail = idle_chips(sp.check_output(['npu-smi','info'],text=True,timeout=30))
    if not set(chips)<=avail:
        return False
    p = b.LOG/'p06-state.json'
    if not p.exists():
        return False
    old = b.read(p)
    if name not in old['running'] and name not in old['finished']:
        return False
    partners = [i^1 for i in chips]
    if set(partners)<=avail:
        # Wait until a starting V3 worker has actually bound its chips.
        return name in old['finished']
    if any(i in avail for i in partners):
        return False
    for f in (p,b.LOG/'p07-bio-state.json'):
        if f.exists():
            s = b.read(f)
            pid = s['running'].get(name)
            if pid and s['devices'][name]==partners:
                cmd = Path('/proc',str(pid),'cmdline')
                if cmd.exists() and name.encode() in cmd.read_bytes().split(b'\0'):
                    return True
    return False


def environment(name,chips):
    if not available(name,chips):
        raise RuntimeError('Assigned logical chips unavailable')
    if len(chips)>1:
        os.environ.update(b.queue.network())
    cache = Path('.local/engine-cache')/name/'p11-v6'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=','.join(map(str,chips)),
        VLLM_WORKER_MULTIPROC_METHOD='spawn',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',VLLM_USE_MODELSCOPE='false',VLLM_NO_USAGE_STATS='1',
        DO_NOT_TRACK='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false',VLLM_CACHE_ROOT=str((cache/'vllm').resolve()),
        TRITON_CACHE_DIR=str((cache/'triton').resolve()),VLLM_LOGGING_LEVEL='INFO',
        VLLM_DISABLE_COMPILE_CACHE='0',VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS='30')


def worker(name,phase):
    reg = b.verify()
    base = b.ROOT/'bank'/name
    cards = reg['devices'][name]
    if phase=='extension':
        from .analysis import gate
        gate()
    if b.sealed(name,phase).exists():
        raise FileExistsError('Bank already complete')
    environment(name,cards)
    from vllm import LLM
    print('loading',name,cards,phase,flush=True)
    llm = LLM(model=str(Path(os.environ['LA_MODELS'])/name),**reg['engine'][name])
    try:
        runtime = b.v3.runtime(llm,{'engine':reg['engine'][name]})
        if runtime!=b.read(b.v2.SERIES/name/'protocol.json')['runtime']:
            raise ValueError('Engine changed')
        b.save(base/'protocol.json',dict(registration=b.sha(b.REG),name=name,devices=cards,runtime=runtime))
        print('runtime',runtime,flush=True)
        views,_ = b.v2.get_inputs()
        for k,i in enumerate(b.PHASES[phase],1):
            b.one(name,i,views[i],llm)
            print('recorded',name,phase,k,'of',len(b.PHASES[phase]),flush=True)
        result = b.summary(name,phase)
        b.verify()
        print('replayed',name,result['calls'],flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)
    b.save(b.sealed(name,phase),result)
    print('DONE',name,phase,flush=True)


if __name__=='__main__' and sys.argv[1:2]==[b.v2.GEMMA]:
    os.environ['LA_GEMMA_BF16'] = '1'
if __name__ in ('__main__','__mp_main__') and os.environ.get('LA_GEMMA_BF16')=='1':
    from experiments.ascend_gemma import GemmaFinder, MODULE, ATTN
    if MODULE in sys.modules or ATTN in sys.modules:
        raise RuntimeError('Install Gemma guard before Ascend')
    sys.meta_path.insert(0,GemmaFinder())

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    worker(*sys.argv[1:])
