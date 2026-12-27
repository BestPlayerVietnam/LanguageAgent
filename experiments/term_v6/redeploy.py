"""Deployment-only amendment. Keep the 2B tape and move pre-generation stalls."""
import argparse
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from . import bank as b, worker

FIRST = b.MODELS[0]
LARGE = b.MODELS[-1]
PRIOR = '581d54ecec30eb33848fe92c6eb9de4c23710259bbac589b909eb28d5bdede6d'
REG = b.LOG/'p11-relocation.json'
STATE = b.LOG/'p11-relocated-state.json'


def manifest():
    if b.sha(b.REG)!=PRIOR:
        raise ValueError('Different collection protocol')
    b.verify()
    return dict(parent=PRIOR,analysis=b.sha(b.LOG/'p11-analysis-registration.json'),
                migration=b.sha(Path('experiments/term_v6/redeploy.py')),
                failed_before_generation=list(b.MODELS[1:]),slots=[2,6])


def device_free(chip):
    info = sp.check_output(['npu-smi','info'],text=True,timeout=30)
    avail = worker.idle_chips(info)
    if chip==2:
        return {2,3}<=avail
    if chip==6 and b.sealed(FIRST,'pilot').exists():
        return worker.available(FIRST,[6])
    return False


def runtime_path(name,phase):
    base = b.ROOT/'bank'/name
    if name==FIRST and phase=='pilot':
        return base/'protocol.json'
    return base/(phase+'-runtime.json')


def checked(name,phase):
    p = runtime_path(name,phase)
    obj = b.read(p)
    if (obj['registration']!=PRIOR or obj['name']!=name or
            obj['runtime']!=b.read(b.v2.SERIES/name/'protocol.json')['runtime']):
        raise ValueError('Incompatible runtime')
    if phase=='pilot' and name==FIRST:
        if obj['devices']!=b.read(b.REG)['devices'][name]:
            raise ValueError('Unexpected inherited chip')
    elif (obj['relocation']!=b.sha(REG) or obj['phase']!=phase or
          obj['devices'] not in ([[2,6]] if name==LARGE else [[2],[6]])):
        raise ValueError('Wrong placement')
    return b.sha(p)


def execute(name,phase,chips):
    if b.read(REG)!=manifest() or b.sealed(name,phase).exists():
        raise ValueError('Registration or completed run')
    if phase=='extension':
        from .analysis import gate
        gate()
    if name==FIRST and phase=='pilot':
        raise ValueError('Never repeat the inherited worker')
    if chips not in ([[2,6]] if name==LARGE else [[2],[6]]):
        raise ValueError('Unsupported placement')
    if not all(device_free(i) for i in chips):
        raise ValueError('Chips busy')
    if len(chips)>1:
        os.environ.update(b.queue.network())
    cache = Path('.local/engine-cache')/name/'p11-isolated'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=','.join(map(str,chips)),
        VLLM_WORKER_MULTIPROC_METHOD='spawn',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',VLLM_USE_MODELSCOPE='false',VLLM_NO_USAGE_STATS='1',
        DO_NOT_TRACK='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false',VLLM_CACHE_ROOT=str((cache/'vllm').resolve()),
        TRITON_CACHE_DIR=str((cache/'triton').resolve()),VLLM_LOGGING_LEVEL='INFO',
        VLLM_DISABLE_COMPILE_CACHE='0',VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS='30')
    from vllm import LLM
    print('loading',name,chips,phase,flush=True)
    engine = b.read(b.REG)['engine'][name]
    llm = LLM(model=str(Path(os.environ['LA_MODELS'])/name),**engine)
    try:
        runtime = b.v3.runtime(llm,{'engine':engine})
        b.save(runtime_path(name,phase),dict(registration=PRIOR,relocation=b.sha(REG),phase=phase,
                                                  name=name,devices=chips,runtime=runtime))
        checked(name,phase)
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


def schedule(phase,resume):
    import fcntl
    with (b.LOG/'p11-relocated.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if STATE.exists() and any(Path('/proc',str(v['pid'])).exists()
                                  for v in b.read(STATE)['running'].values()):
            raise RuntimeError('Check running workers')
        if phase=='extension':
            from .analysis import gate
            gate()
        old = b.read(b.STATE)
        if set(old['failed'])!=set(b.MODELS[1:]) or old['registration']!=PRIOR:
            raise RuntimeError('Unknown prior state')
        if not REG.exists():
            for m in b.MODELS[1:]:
                root = b.ROOT/'bank'/m
                if any(root.glob('raw/*/*.json.gz')) or (root/'protocol.json').exists():
                    raise RuntimeError('Unexpected prior replies')
        b.save(REG,manifest())
        signature = b.sha(REG)
        running,done,failed,placements = {},{},{},{}
        pending = set(b.MODELS)
        def mark(status):
            obj = dict(pid=os.getpid(),stage=phase,phase=status,registration=signature,
                       pending=sorted(pending),failed=failed,verified=done,updated=int(time.time()),
                       running={k:dict(pid=v.pid,devices=placements[k]) for k,v in running.items()})
            tmp = STATE.with_suffix('.tmp')
            tmp.write_text(json.dumps(obj,sort_keys=True))
            tmp.replace(STATE)
        def confirm(name):
            path = b.sealed(name,phase)
            if b.read(path)!=b.summary(name,phase):
                raise ValueError('Different replay')
            checked(name,phase)
            done[name] = b.sha(path)
        try:
            print('REGISTERED',phase,signature,flush=True)
            while pending or running:
                mark('running')
                for m,proc in list(running.items()):
                    rc = proc.poll()
                    if rc is not None:
                        del running[m]
                        if rc:
                            failed[m] = rc
                        else:
                            confirm(m)
                busy = {d for m in running for d in placements[m]}
                for m in b.MODELS:
                    if m not in pending:
                        continue
                    if b.sealed(m,phase).exists():
                        confirm(m)
                        pending.remove(m)
                        continue
                    if phase=='pilot' and m==FIRST:
                        if FIRST in b.read(b.STATE)['failed']:
                            raise RuntimeError('Check first model')
                        continue
                    existing = runtime_path(m,phase)
                    candidates = [[2,6]] if m==LARGE else [[2],[6]]
                    if existing.exists():
                        checked(m,phase)
                        candidates = [b.read(existing)['devices']]
                    try:
                        chips = next((v for v in candidates if not busy.intersection(v)
                                      and all(device_free(i) for i in v)),None)
                    except (sp.SubprocessError,OSError):
                        continue
                    if not chips:
                        continue
                    if b.sha(REG)!=signature or b.read(REG)!=manifest():
                        raise ValueError('Source drift')
                    log = b.LOG/('p11r-'+phase+'-'+b.queue.NAMES[m]+'.log')
                    cmd = [sys.executable,'-B','-u','-m','experiments.term_v6.redeploy',
                           phase,'--model',m,'--devices',','.join(map(str,chips))]
                    with log.open('a' if resume else 'x') as out:
                        running[m] = sp.Popen(cmd,stdout=out,stderr=sp.STDOUT,stdin=sp.DEVNULL,
                                               start_new_session=True)
                    placements[m] = chips
                    busy.update(chips)
                    pending.remove(m)
                    mark('running')
                    print('START',m,chips,running[m].pid,flush=True)
                mark('running')
                if pending or running:
                    time.sleep(20)
            if failed or set(done)!=set(b.MODELS):
                raise RuntimeError(str(failed))
            if b.sha(REG)!=signature or b.read(REG)!=manifest():
                raise RuntimeError('Registration changed')
            b.save(b.ROOT/phase/'bank.json',dict(stage=phase,registration=PRIOR,verified=done,
                   relocation=signature,runtimes={m:checked(m,phase) for m in b.MODELS}))
            mark('complete')
        except Exception:
            mark('blocked')
            raise


if __name__=='__main__' and b.v2.GEMMA in sys.argv:
    os.environ['LA_GEMMA_BF16'] = '1'
if __name__ in ('__main__','__mp_main__') and os.environ.get('LA_GEMMA_BF16')=='1':
    from experiments.ascend_gemma import GemmaFinder, MODULE, ATTN
    if MODULE in sys.modules or ATTN in sys.modules:
        raise RuntimeError('Gemma guard must precede Ascend')
    sys.meta_path.insert(0,GemmaFinder())

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=b.PHASES)
    parser.add_argument('--model',choices=b.MODELS)
    parser.add_argument('--devices')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if args.model:
        execute(args.model,args.stage,[int(x) for x in args.devices.split(',')])
    else:
        schedule(args.stage,args.resume)
