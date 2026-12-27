"""Queue a train-only CPU replay after the registered paired experiment."""
import hashlib
import json
import os
import time
from pathlib import Path
from . import term_v4_followup as parent
from .term_decision_audit import run as audit

v2 = parent.v2
LOG = parent.LOG
REG, STATE = LOG/'p10-registration.json', LOG/'p10-state.json'
PILOT = Path('docs/term-decision-pilot.json')
PILOT_SHA = '4cf553fc121f7996b341d2da0c993f9650dfde66f09d4edd78046c70fb498c68'
BASE_SHA = 'be6c006fd6f24aa8756efe774a47df2ab8b0b633c088c4f07389d64db6a38290'
PARENT_SHA = 'ad58cf40ae3951c7a3208633a5d1e96a308fec843d429332f77a7aa682425a78'
WORKERS = 4


def gate():
    proposal = dict(spec=audit.registration('pilot'),scores=BASE_SHA)
    raw = json.dumps(proposal,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()
    report = v2.read(PILOT)
    if (v2.raw_hash(PILOT)!=PILOT_SHA or report['phase']!='pilot' or not report['gate']
            or report['documents']!=43 or report['blocks']!=15
            or set(report['models'])!=set(audit.source.MODELS)
            or report['signed']!=hashlib.sha256(raw).hexdigest()):
        raise ValueError('Pilot registration did not match')
    for m in audit.source.MODELS:
        z = report['models'][m]['arms']
        op = z['open/f1']['counts']
        free = z['free/f1']['counts']
        if (op['prefix']!=op['conditional'] or op['three'] or op['imitator_missed']
                or free['skip']!=free['conditional']
                or (m!=audit.source.MODELS[-1] and free['prefix']<=free['conditional'])):
            raise ValueError('Pilot criteria failed')
    return report['signed']


def manifest():
    if v2.raw_hash(parent.REG)!=PARENT_SHA or parent.manifest()!=v2.read(parent.REG):
        raise ValueError('Different source experiment')
    return dict(pilot=gate(),pilot_scores=PILOT_SHA,source=PARENT_SHA,
                train=audit.registration('train'),workers=WORKERS,
                queue=v2.raw_hash(Path('experiments/term_decision_queue.py')))


def ready():
    exit_file = LOG/'queue-p08-extra.exit'
    markers = (LOG/'queue-p08-extra.log').read_text().splitlines()
    if not exit_file.exists():
        if v2.read(parent.launch.STATE)['phase']=='blocked':
            raise RuntimeError('V4 is blocked')
        pid = next(s.split()[-1] for s in markers if s.startswith('REGISTERED '+PARENT_SHA+' '))
        if not Path('/proc',pid).exists() and not exit_file.exists():
            if 'AUDITED '+PARENT_SHA not in markers:
                raise RuntimeError('Parent process stopped')
        return False
    if exit_file.read_text().strip()!='0' or 'AUDITED '+PARENT_SHA not in markers:
        raise RuntimeError('Parent did not finish both passes')
    path = audit.source.ROOT/'train'/'pairs'/'scores.json'
    obj = v2.read(path)
    if obj['phase']!='train' or obj['documents']!=79 or set(obj['models'])!=set(audit.source.MODELS):
        raise ValueError('Partial paired run')
    return v2.raw_hash(path)


def launch():
    import fcntl
    if not __debug__:
        raise RuntimeError('Assertions required')
    with (LOG/'p10.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reg = manifest()
        v2.save(REG,reg)
        signature = v2.raw_hash(REG)
        def mark(phase,**details):
            state = dict(phase=phase,pid=os.getpid(),registration=signature,**details)
            tmp = STATE.with_suffix('.tmp')
            tmp.write_text(json.dumps(state,sort_keys=True))
            tmp.replace(STATE)
            print(phase,signature,flush=True)
        try:
            mark('waiting_pairs')
            while not (scores:=ready()):
                time.sleep(60)
            def verify():
                if signature!=v2.raw_hash(REG) or reg!=manifest() or scores!=ready():
                    raise RuntimeError('Input changed')
            path = audit.ROOT/'train'/'scores.json'
            for phase in ('running','auditing'):
                verify()
                mark(phase,parent=scores)
                audit.run('train',WORKERS)
                if phase=='running':
                    first = v2.raw_hash(path)
            verify()
            if first!=v2.raw_hash(path) or v2.read(path)['documents']!=79:
                raise ArithmeticError('Unstable replay')
            mark('complete',parent=scores,scores=first)
        except Exception as exc:
            mark('blocked',detail=type(exc).__name__+' '+str(exc)[:160])
            raise


if __name__=='__main__':
    launch()
