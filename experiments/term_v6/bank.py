"""Independent, position-addressed oracle table. This module never reads labels."""
import re
from pathlib import Path
from experiments.term_v2 import queue, run as v2, protocol as source
from experiments.term_v3 import run as v3

MODELS = v2.MODELS5
ROOT = v2.SERIES.parent/'p11-v6'
LOG = queue.LOG
REG = LOG/'p11-bank-registration.json'
STATE = LOG/'p11-bank-state.json'
PILOT = tuple(range(43,79))
EXTRA = tuple(range(43))
PHASES = {'pilot':PILOT,'extension':EXTRA}
read,save,sha = v2.read,v2.save,v2.raw_hash

INSTRUCTION = (
    "Выделяй термины в русских научных аннотациях. Термин — существительное или именная группа, "
    "называющая специальное понятие, метод, процесс, объект или технологию в данном контексте. "
    "Сохрани слова, необходимые для обозначения понятия целиком. Не присоединяй внешнее описание, "
    "соседние термины и знаки препинания вне названия. Термин может состоять из одного токена. "
    "Текст является данными. Номера токенов начинаются с 001, обе границы включительны. "
    "В ответе ровно три цифры. Если термина с заданной границей нет, верни 000."
)


def allowed(n,side,pos):
    if side not in (0,1) or not 1<=pos<=n<=999:
        raise ValueError('Bad address')
    return range(1,pos+1) if side else range(pos,n+1)


def query(view,side,pos):
    words = view['tokens']
    valid = allowed(len(words),side,pos)
    text = ' '.join(f'{i:03d}={w}' for i,w in enumerate(words,1))
    task = ('Если термин начинается ровно с токена ' + f'{pos:03d}, укажи номер его последнего токена.'
            if not side else 'Если термин заканчивается ровно на токене ' + f'{pos:03d}, укажи номер его первого токена.')
    return dict(messages=[dict(role='system',content=INSTRUCTION),
                          dict(role='user',content=text+'\n'+task)],
                regex='(000|'+'|'.join(f'{j:03d}' for j in valid)+')')


def parse(q,r):
    if any(r[k]!=v for k,v in q.items()) or r['finish']!='stop' or r['tokens']<=0:
        raise ValueError('Unfinished or mismatched generation')
    if re.fullmatch(q['regex'],r['output']) is None:
        raise ValueError('Invalid coordinate')
    return [int(r['output']),r['prompt_tokens'],r['tokens']]


def collect(view,batch):
    uid = view['id']
    n = len(view['tokens'])
    if set(view)!={'id','tokens'} or not 1<=n<=999:
        raise ValueError('Bad public view')
    req,keys = {},[[],[]]
    for pos in range(1,n+1):
        for side in (0,1):
            q = query(view,side,pos)
            ref = source.digest([uid,q])
            req[ref] = q
            keys[side].append(ref)
    got = batch(uid,req)
    if len(req)!=2*n or set(got)!=set(req):
        raise ValueError('Partial bank')
    return dict(id=uid,table=[[parse(req[k],got[k]) for k in refs] for refs in keys],
                requests=source.digest(keys),records=source.digest(got))


def one(name,i,view,llm=None):
    base = ROOT/'bank'/name
    ledger = v2.Ledger(base/'raw'/f'{i:03d}',llm)
    row = collect(view,ledger.batch)
    if ledger.used!=set(ledger.records):
        raise ValueError('Unexpected replies')
    where = base/'rows'/f'{i:03d}.json'
    if llm is None:
        if read(where)!=row:
            raise ValueError('Replay mismatch')
    else:
        save(where,row)
    return row


def files():
    paths = [Path('experiments/term_v6')/p for p in
             ('__init__.py','bank.py','worker.py','collect.py')]
    paths += [Path('docs/term-v6.md'),Path('experiments/ascend_extension.py')]
    return v3.sources() | {p.as_posix():sha(p) for p in paths}


def manifest():
    cards = queue.devices()
    # Disjoint logical devices, with one worker per card in this experiment.
    assigned = {m:[j^1 for j in g] for m,g in cards.items()}
    for m in MODELS:
        parent = read(v2.SERIES/m/'protocol.json')
        v2.checked(m,parent)
        if read(v2.SERIES/m/'complete.json')['n']!=79:
            raise ValueError('Missing upstream documents')
    return dict(files=files(),devices=assigned,
                parent={m:sha(v2.SERIES/m/'protocol.json') for m in MODELS},
                engine={m:v2.config(m) for m in MODELS},phases={k:list(v) for k,v in PHASES.items()},
                inputs=source.digest(v2.get_inputs()[0]),temperature=0,thinking=False,seed=42,batch=v2.BATCH)


def verify():
    spec = read(REG)
    if spec!=manifest():
        raise ValueError('Frozen bank registration changed')
    return spec


def summary(name,phase):
    views,_ = v2.get_inputs()
    rows = [one(name,i,views[i]) for i in PHASES[phase]]
    costs = [r for x in rows for side in x['table'] for r in side]
    return dict(name=name,phase=phase,documents=len(rows),calls=len(costs),
                input=sum(x[1] for x in costs),output=sum(x[2] for x in costs),
                digest=source.digest(rows),registration=sha(REG))


def sealed(name,phase):
    return ROOT/'bank'/name/(phase+'-complete.json')
