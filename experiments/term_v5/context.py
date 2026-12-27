"""Textual V3 memory experiment. Consume audited native responses only."""
from collections import Counter
import numpy as np
from experiments.term_v3 import run as v3, study as editor
from experiments.term_v3_bio import run as bio
from . import run, controller, learn
from .run import v2

ORDERS = editor.ORDERS
LEVELS = ('short','pad','mask','shuffle','local','outside','real')
POLICIES = ('read','closed')
FAMILIES = {
    'memory': {
        'content':('real/read/f1','mask/read/f1'),
        'alignment':('real/read/f1','shuffle/read/f1'),
        'padding':('pad/read/f1','short/read/f1'),
        'addresses':('mask/read/f1','pad/read/f1'),
        'outside':('real/read/f1','local/read/f1'),
        'local':('real/read/f1','outside/read/f1')},
    'policy': {
        'agency':('real/closed/f1','real/read/f1'),
        'agency_mask':('mask/closed/f1','mask/read/f1'),
        'agency_x_content':('real/closed/f1','real/read/f1','mask/closed/f1','mask/read/f1'),
        'math':('real/closed/f1','real/closed/map'),
        'agency_x_math':('real/closed/f1','real/read/f1','real/closed/map','real/read/map')}
}
ARMS = tuple('/'.join((level,mode,d)) for level in LEVELS for mode in POLICIES for d in ('map','f1'))


def key(level,order):
    return editor.key(level,'pre_linked',order)


def extract(table,row,raw):
    spans = [s for page in table.pages for s,a,b in page]
    if (row['id']!=table.uid or row['pool']!='pool'
            or [[tuple(s) for s in g['catalog']] for g in row['groups']]!=
               [[s for s,a,b in page] for page in table.pages]):
        raise ValueError('Different V3 memory catalog')
    lengths = Counter()
    for g in row['groups']:
        if g['pivot'] is None:
            continue
        for order in ORDERS:
            actual = {}
            for level in LEVELS:
                ref = g['table'][key(level,order)]
                if ref['N']['ref']!=ref['Y']['ref']:
                    raise ValueError('Expected blind coupled editor')
                entry = raw[ref['N']['ref']]
                if entry['id']!=table.uid:
                    raise ValueError('Mismatched reply')
                actual[level] = entry['prompt_tokens']
                lengths[level] += actual[level]
            if (len({n for k,n in actual.items() if k!='short'})!=1
                    or not 0<actual['short']<actual['real']):
                raise ValueError('Context token counts differ')
    votes = {}
    for order in ORDERS:
        votes[order] = {}
        for level in LEVELS:
            k = key(level,order)
            if (k in row['failed'])==(k in row['pred']):
                raise ValueError('Inconsistent editor status')
            if k in row['failed']:
                votes[order][level] = None
                continue
            selected = set(map(tuple,row['pred'][k]))
            if not selected.issubset(spans) or len(selected)!=len(row['pred'][k]):
                raise ValueError('Out of catalog vote')
            votes[order][level] = np.asarray([float(s in selected) for s in spans])
    return votes,lengths


def audited(name,encoding,views,tables):
    _,cache = v2.get_inputs()
    native = v3.SERIES['pool'] if encoding=='id' else bio.SERIES
    votes,usage = [],Counter()
    for i,(v,t) in enumerate(zip(views,tables,strict=True)):
        if encoding=='id':
            row,raw = v3.run_one(native/name,name,i,v,cache,'pool')
        else:
            row,raw,_,_ = bio.execute(name,i,v,cache)
        packed,lens = extract(t,row,raw)
        votes.append(packed)
        usage.update(lens)
    return votes,usage


def fit_joint(stack,votes,order):
    samples = []
    for i in sorted(stack):
        d,y,x,a = stack[i]
        col = votes[i][order]['real']
        if col is not None:
            samples.append((d,y,np.column_stack((x,col)),a))
    return learn.fit_offset(samples),len(samples)


def test_one(table,base,ans,columns,theta):
    pred,trace,failed = {},{},[]
    for level in LEVELS:
        signal = columns[level]
        if signal is None:
            failed.append(level)
            for k in ARMS:
                if k.startswith(level+'/'):
                    pred[k] = []
            continue
        for mode in POLICIES:
            ids = []
            def ask(i):
                ids.append(i)
                return ans.boundary[i]
            result,a = controller.play(table,base,theta[:-1],mode,ask,theta[-1]*signal)
            if len(ids)!=len(table.pages):
                raise ValueError('Expected one question per group')
            if mode=='read' and [r[0] for r in a['transcript']]!=[p.address for p in base.prior]:
                raise ValueError('Unexpected change in read policy')
            trace[level+'/'+mode] = dict(signature=a['signature'],queries=len(ids),
                                          addresses=[r[0] for r in a['transcript']])
            for k,v in result.items():
                pred[level+'/'+mode+'/'+k] = v
    return dict(pred=pred,trace=trace,failed=failed)


def work(task):
    name,encoding,out = task
    views,data,tables,refs,folds,gold = run.paired(name,'train')
    votes,usage = audited(name,encoding,views,tables)
    records,registry = [None]*len(views),{}
    for block in sorted(set(folds)):
        fit,stack,journal = learn.stack_inputs(data,tables,gold,folds,block)
        params = {o:fit_joint(stack,votes,o) for o in ORDERS}
        registry[block] = dict(inner=journal,fit={o:dict(beta=b.tolist(),n=n) for o,(b,n) in params.items()})
        for i,k in enumerate(folds):
            if k!=block:
                continue
            d,a = data[i]
            b = controller.base(d,fit,a.semantic)
            if refs[i]['train_ids']!=list(fit.train_ids):
                raise ValueError('Different training groups')
            records[i] = dict(id=d.uid,orders={o:test_one(tables[i],b,a,votes[i][o],params[o][0])
                                                for o in ORDERS})
            for entry in records[i]['orders'].values():
                for p in entry['pred'].values():
                    run.v4.DocumentTools.from_public(views[i],p)
    path = out/name/'rows.json'
    v2.save(path,dict(fits=registry,rows=records,editor_tokens=usage))
    print('PAIRED',encoding,name,flush=True)
    return name,v2.raw_hash(path)


def summarize(rows,gold,w):
    if len(rows)!=len(gold):
        raise ValueError('Missing documents')
    common = [all(not r['orders'][o]['failed'] for o in ORDERS) for r in rows]
    valid_gold = [y for y,ok in zip(gold,common,strict=True) if ok]
    points,draws,valid = {},{},{}
    for arm in ARMS:
        pt,dist,ok_values = [],[],[]
        for o in ORDERS:
            pred = [r['orders'][o]['pred'][arm] for r in rows]
            stats,boot = run.measure(pred,gold,w)
            pt.append(stats['micro'])
            dist.append(boot)
            if any(valid_gold):
                chosen = [p for p,ok in zip(pred,common,strict=True) if ok]
                ok_values.append(run.measure(chosen,valid_gold,np.ones((1,len(chosen)),int))[0]['micro'])
        points[arm] = float(np.mean(pt))
        draws[arm] = np.mean(dist,axis=0)
        valid[arm] = float(np.mean(ok_values)) if ok_values else None
    errors = Counter(s for r in rows for o in ORDERS for s in r['orders'][o]['failed'])
    return points,draws,dict(common=sum(common),valid=valid,failed_by_level=errors)


def calculate(encoding,workers):
    if encoding not in ('id','bio'):
        raise ValueError('Unknown format')
    native = v3.SERIES['pool'] if encoding=='id' else bio.SERIES
    out = run.ROOT/('context-'+encoding)
    parent = v2.read(native/'scores.json')
    if (set(parent['models'])!=set(run.MODELS) or parent['documents']!=79 or parent['pool']!='pool'
            or (encoding=='bio' and parent['parent_sha256']!=v2.raw_hash(bio.PARENT/'scores.json'))):
        raise ValueError('Missing complete V3 audit')
    views,_,_,_,folds,gold = run.inputs('train')
    w = run.weights(folds)
    hashes = run.jobs([(name,encoding,out) for name in run.MODELS],work,workers)
    stats,draws,detail = {},{},{}
    for name in run.MODELS:
        path = out/name/'rows.json'
        obj = v2.read(path)
        if hashes[name]!=v2.raw_hash(path) or [r['id'] for r in obj['rows']]!=[v['id'] for v in views]:
            raise ValueError('Mismatched context results')
        stats[name],draws[name],aux = summarize(obj['rows'],gold,w)
        detail[name] = dict(means=stats[name],rows=hashes[name],editor_tokens=obj['editor_tokens'],**aux)
    means,effects = run.compare(stats,draws,FAMILIES)
    result = dict(encoding=encoding,documents=len(views),blocks=len(set(folds)),means=means,effects=effects,
                  v3=v2.raw_hash(native/'scores.json'),v5=v2.raw_hash(run.ROOT/'train/scores.json'),models=detail)
    v2.save(out/'scores.json',result)
    print('CONTEXT',encoding,effects['content'],flush=True)
