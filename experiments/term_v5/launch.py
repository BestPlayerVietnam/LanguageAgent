"""Only CPU replays, no changes to upstream processes or data."""
import os
import time
import json
from pathlib import Path
from experiments.term_v3_bio import run as bio
from experiments.term_v4 import launch as v4
from . import run, context, stable, pathways

v2 = run.v2
LOG = v4.STATE.parent
REG = LOG/'p09-registration.json'
STATE = LOG/'p09-state.json'
WORKERS = 4
STAGES = ('train','id','bio')


def manifest():
    files = sorted(Path('experiments/term_v5').glob('*.py'))+[Path('docs/term-v5-context.md')]
    if (v2.read(v4.REGISTRATION)!=run.v4.specification('train')
            or v2.read(bio.REGISTRATION)['code']!=bio.sources()
            or v2.read(bio.REGISTRATION)['id_registration']!=v2.raw_hash(bio.ID_REGISTRATION)):
        raise ValueError('Incompatible upstream registration')
    return dict(v5=run.spec('train'), code={p.as_posix():v2.raw_hash(p) for p in files},
                parents={p.name:v2.raw_hash(p) for p in (v4.REGISTRATION,bio.REGISTRATION,bio.ID_REGISTRATION)},
                workers=WORKERS,stages=list(STAGES),context=list(context.ARMS))


def ready(stage,reg):
    if stage not in STAGES:
        raise ValueError('Unknown stage')
    if stage=='train':
        path,source,folder = v4.STATE,v4.REGISTRATION,run.source.ROOT/'train'
    elif stage=='id':
        path,source,folder = LOG/'p06-handoff.json',bio.ID_REGISTRATION,bio.PARENT
    else:
        path,source,folder = bio.STATE,bio.REGISTRATION,bio.SERIES
    obj = v2.read(path)
    if obj['registration']!=reg['parents'][source.name]:
        raise ValueError('Different parent')
    if obj['phase']=='blocked':
        raise RuntimeError('Blocked parent '+stage)
    if obj['phase']!='complete':
        return None
    if stage=='id' and v2.read(LOG/'p06-state.json')['phase']!='complete':
        return None
    scores = folder/'scores.json'
    data = v2.read(scores)
    if data['documents']!=79 or set(data['models'])!=set(run.MODELS):
        raise ValueError('Partial audit')
    return v2.raw_hash(scores)


def launch():
    import fcntl
    if not __debug__:
        raise RuntimeError('Enable assertions')
    with (LOG/'p09.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reg = manifest()
        v2.save(REG,reg)
        signature = v2.raw_hash(REG)
        completed = {}
        def mark(phase,stage,detail=''):
            state = dict(phase=phase,stage=stage,pid=os.getpid(),detail=detail,updated=int(time.time()),
                         registration=signature,completed=completed)
            tmp = STATE.with_suffix('.tmp')
            tmp.write_text(json.dumps(state,sort_keys=True))
            tmp.replace(STATE)
        print('REGISTERED',signature,os.getpid(),flush=True)
        for stage in STAGES:
            try:
                while True:
                    mark('waiting',stage)
                    parent = ready(stage,reg)
                    if parent:
                        break
                    time.sleep(60)
                folder = run.ROOT/('train' if stage=='train' else 'context-'+stage)
                v2.save(folder/'queue.json',dict(parent=parent,stage=stage,registration=signature))
                for phase in ('running','auditing'):
                    if reg!=manifest() or signature!=v2.raw_hash(REG) or parent!=ready(stage,reg):
                        raise RuntimeError('Source drift')
                    mark(phase,stage)
                    if stage=='train':
                        run.calculate(stage,WORKERS)
                        pathways.calculate(stage,WORKERS)
                        stable.calculate(stage,WORKERS)
                    else:
                        context.calculate(stage,WORKERS)
                if parent!=ready(stage,reg) or reg!=manifest():
                    raise RuntimeError('Changed parent')
                files = ['scores.json']+(['pathways.json','stable.json'] if stage=='train' else [])
                completed[stage] = {k:v2.raw_hash(folder/k) for k in files}
                print('AUDITED',stage,completed[stage],flush=True)
            except Exception as exc:
                mark('blocked',stage,str(exc))
                raise
        mark('complete',stage)


if __name__=='__main__':
    launch()
