"""Queue CPU-only supplemental analyses behind the successful V4 replay."""
import os
import time
from pathlib import Path
from .term_pairs import run as pairs
from .term_v4 import launch, source
from .term_v4_controls import main as controls

v2 = source.v2
LOG = launch.STATE.parent
REG = LOG/'p08-extra-registration.json'


def manifest():
    return dict(parent=v2.raw_hash(launch.REGISTRATION),
                code=v2.raw_hash(Path('experiments/term_v4_followup.py')),
                supplementary=pairs.registration('train'))


def run():
    import fcntl
    if not __debug__:
        raise RuntimeError('Assertions required')
    with (LOG/'p08-extra.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = manifest()
        if spec['supplementary']['parent']!=v2.read(launch.REGISTRATION):
            raise ValueError('Different parent')
        v2.save(REG, spec)
        signature = v2.raw_hash(REG)
        print('REGISTERED', signature, os.getpid(), flush=True)
        while True:
            state = v2.read(launch.STATE)
            if state['registration']!=spec['parent'] or state['phase']=='blocked':
                raise ValueError('Parent blocked')
            if state['phase']=='complete':
                break
            if not Path('/proc',str(state['pid'])).exists():
                raise RuntimeError('Parent stopped')
            time.sleep(60)
        for task in (controls,pairs.run):
            for _ in range(2):
                if signature!=v2.raw_hash(REG) or manifest()!=spec:
                    raise RuntimeError('Supplementary registration changed')
                task('train')
        print('AUDITED', signature, flush=True)


if __name__=='__main__':
    run()
