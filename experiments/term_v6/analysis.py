"""Audit every reply twice. Only a signed successful pilot can unlock more generation."""
from pathlib import Path
from experiments.term_v5 import run as source
from experiments.term_v4 import launch as v4
from . import bank as b, redeploy, study

REG = b.LOG/'p11r-analysis-registration.json'
STATE = b.LOG/'p11r-state.json'
PHASES = {'pilot':b.PILOT,'train':tuple(range(79))}
WORKERS = 4


def manifest():
    paths = sorted(Path('experiments/term_v6').glob('*.py')) + [
        Path('experiments/term_boundary_screen.py'),Path('docs/term-boundary-screen.md')]
    if b.read(b.REG)!=b.manifest() or source.v4.specification('train')!=b.read(v4.REGISTRATION):
        raise ValueError('Different parent settings')
    if b.read(redeploy.REG)!=redeploy.manifest():
        raise ValueError('Different relocation record')
    return dict(code={p.as_posix():b.sha(p) for p in paths},v5=source.spec('train'),
                relocation=b.sha(redeploy.REG),
                v4_registration=b.sha(v4.REGISTRATION),bank=b.sha(b.REG),
                scores_v2=b.sha(b.v2.SERIES/'scores.json'),
                primary={k:list(v) for k,v in study.PRIMARY.items()},
                secondary={k:list(v) for k,v in study.SECONDARY.items()},
                ids={k:list(v) for k,v in PHASES.items()},workers=WORKERS)


def verify_bank(stage):
    index = b.ROOT/stage/'bank.json'
    obj = b.read(index)
    if obj['stage']!=stage or obj['registration']!=b.sha(b.REG) or set(obj['verified'])!=set(b.MODELS):
        raise ValueError('Bank index mismatch')
    if obj['relocation']!=b.sha(redeploy.REG):
        raise ValueError('Different placement registration')
    for m in b.MODELS:
        if (redeploy.checked(m,stage)!=obj['runtimes'][m]
                or b.sha(b.sealed(m,stage))!=obj['verified'][m]):
            raise ValueError('Bank runtime mismatch')
    return b.sha(index)


def inputs_signature(phase):
    spec = manifest()
    if spec!=b.read(REG):
        raise ValueError('Protocol drift')
    st = b.read(v4.STATE)
    if st['registration']!=spec['v4_registration'] or st['phase']!='complete':
        raise ValueError('Wait for V4')
    stages = ['pilot'] if phase=='pilot' else ['pilot','extension']
    return dict(registration=b.sha(REG),phase=phase,banks={s:verify_bank(s) for s in stages},
                v4=b.sha(source.source.ROOT/'train'/'scores.json'))


def work(job):
    name,phase = job
    views,data,_,refs,folds,gold = source.paired(name,'train')
    forms = b.v2.morphology()
    ids = PHASES[phase]
    raw = {}
    for stage in (['pilot'] if phase=='pilot' else ['pilot','extension']):
        if b.summary(name,stage)!=b.read(b.sealed(name,stage)):
            raise ValueError('Reply audit failed')
        for i in b.PHASES[stage]:
            r = b.read(b.ROOT/'bank'/name/'rows'/f'{i:03d}.json')
            if r['id']!=views[i]['id']:
                raise ValueError('Wrong position')
            raw[i] = r['table']
    if set(raw)!=set(ids):
        raise ValueError('Wrong bank coverage')
    xs = [route.public(data[i][0],views[i],forms) for i in ids]
    records = study.calculate(xs,[data[i][1] for i in ids],[raw[i] for i in ids],
                              [gold[i] for i in ids],[folds[i] for i in ids],
                              [refs[i]['draft_cost'] for i in ids])
    for i,r in zip(ids,records,strict=True):
        expected = [views[j]['id'] for j in ids if folds[j]!=folds[i]]
        if r['trained']!=expected:
            raise ValueError('Incorrect calibration set')
        if phase=='train':
            for key in ('semantic','adaptive'):
                if r['pred']['v4/'+key]!=refs[i]['pred'][key+'/f1']:
                    raise ValueError('Unmatched V4 control')
        for spans in r['pred'].values():
            source.v4.DocumentTools.from_public(views[i],spans)
    p = b.ROOT/phase/name/'rows.json'
    b.save(p,records)
    print('REPLAYED',name,phase,len(ids),flush=True)
    return name,b.sha(p)


def compute(phase):
    if phase=='train':
        gate()
    folder = b.ROOT/phase
    spec = inputs_signature(phase)
    b.save(folder/'registration.json',spec)
    hashes = source.jobs([(m,phase) for m in b.MODELS],work,WORKERS)
    views,_,_,_,folds,gold = source.inputs('train')
    ids = PHASES[phase]
    rows = {}
    for name in b.MODELS:
        path = folder/name/'rows.json'
        rows[name] = b.read(path)
        if b.sha(path)!=hashes[name] or [v['id'] for v in rows[name]]!=[views[i]['id'] for i in ids]:
            raise ValueError('Corrupt rows')
    result = study.evaluate(rows,[gold[i] for i in ids],[folds[i] for i in ids])
    if inputs_signature(phase)!=spec:
        raise ValueError('Inputs changed')
    b.save(folder/'scores.json',result|dict(phase=phase,rows=hashes,inputs=b.sha(folder/'registration.json')))
    return b.sha(folder/'scores.json')


def gate():
    folder = b.ROOT/'pilot'
    record = b.read(folder/'audited.json')
    report = b.read(folder/'scores.json')
    if (b.read(folder/'registration.json')!=inputs_signature('pilot')
            or report['inputs']!=b.sha(folder/'registration.json')
            or record!=dict(phase='pilot',registration=b.sha(REG),passes=2,scores=b.sha(folder/'scores.json'))
            or report['documents']!=len(b.PILOT) or report['phase']!='pilot'
            or set(report['models'])!=set(b.MODELS) or set(report['primary'])!=set(study.PRIMARY)
            or any(report['rows'][m]!=b.sha(folder/m/'rows.json') for m in b.MODELS)):
        raise ValueError('Incomplete pilot')
    if not passed(report):
        raise ValueError('Quality gate closed')


def passed(report):
    if set(report['primary'])!=set(study.PRIMARY):
        raise ValueError('Incomplete family')
    yes = all(z['family']==len(study.PRIMARY) and z['bonferroni95'][0]>0
              for z in report['primary'].values())
    if report['pass_quality']!=yes:
        raise ValueError('Gate mismatch')
    return yes
