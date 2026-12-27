"""Falsifiable audit of p08 decisions. No new generations, frozen parent data and folds."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from experiments.term_pairs import run as pairs, solver
from experiments.term_v5 import run as pilot, learn
from experiments.term_v4 import source, model, score, study
from . import certificate as cert

v2 = source.v2
ROOT = source.ROOT.parent/'p10-decision-audit'
ARMS = ('free/f1','free/map','open/f1')
METHODS = ('static','prefix','conditional','skip','imitate')


def registration(phase):
    paths = sorted(Path('experiments/term_decision_audit').glob('*.py'))+[Path('docs/term-decision-protocol.md')]
    return dict(code={p.as_posix():v2.raw_hash(p) for p in paths},pairs=pairs.registration(phase),
                replay=pilot.spec(phase),arms=list(ARMS),methods=list(METHODS))


def oracle(options,ngold):
    """Inaccessible exact upper bound. Each tuple is (true positives, output size)."""
    if not ngold:
        raise ValueError('Missing labels')
    a,b = 0,1
    while True:
        picked = [max(o,key=lambda v:2*v[0]*b-v[1]*a) for o in options]
        top = 2*sum(v[0] for v in picked)
        bot = ngold+sum(v[1] for v in picked)
        if top*b==bot*a:
            return 100*top/bot
        if top*b<bot*a:
            raise ArithmeticError('Non-monotone oracle')
        a,b = top,bot


def alternatives(doc,fit,ans,row,y):
    # This calculation takes place AFTER decisions. It cannot change the policies.
    cnt,options = Counter(),[]
    pred = set(map(tuple,row['pred']['adaptive/f1']))
    cat = {x.span for x in model.flatten(doc)}
    coverage = {t for l,r in cat for t in range(l,r)}
    cnt.update(gold=len(y),tp=len(y&pred),fp=len(pred-y),fn=len(y-pred),missing=len(y-cat),
               inside=len((y&cat)-pred))
    for l,r in y-cat:
        z = set(range(l,r))
        cnt.update(overlap=int(bool(z&coverage)),all_tokens=int(z<=coverage),
                   contained=int(any(k<=l and h>=r for k,h in cat)),
                   endpoints=int(any(k==l for k,h in cat) and any(h==r for k,h in cat)))
    cnt['overlapping_fp'] = sum(any(l<h and k<r for l,r in y) for k,h in pred-y)
    problems = fit.problems(doc,ans.semantic)
    trace = row['trace']['full']['adaptive']
    offset = 0
    for g,prob,addr in zip(doc.groups,problems,trace['targets'],strict=True):
        outs = []
        for j,option in enumerate(prob.options):
            bit = ans.boundary[offset+j]
            posterior = option.outcomes[bit]
            chosen = prob.graph.best([2*x-trace['ratio'] for x in posterior.marginals])
            outs.append(frozenset(g[k].span for k in chosen))
        if outs[addr]!=(pred&{x.span for x in g}):
            raise ValueError('Changed original V4 decision')
        options.append(set((len(o&y),len(o)) for o in outs))
        cnt.update(can_change=int(len(set(outs))>1),can_add_tp=int(any(len(o&y)>len(outs[addr]&y) for o in outs)),
                   alternatives=int(len(g)>1),groups=1)
        offset += len(g)
    return cnt,options


def check_joint(group,fit,tree,mass):
    logits = [sum(v*fit.weights.get(k,0.) for k,v in model.features(x,'full').items()) for x in group]
    h = [fit.joint.get(x.source, np.full((2,2,2),.25)) for x in group]
    matrix = solver.Matrix([x.span for x in group],logits,h)
    paths = Counter()
    for bits,p in mass.items():
        u = bits[0]
        v = bits[1 if len(bits)==2 else 1+u]
        key = ((tree.address,tree.second[u],u,v) if tree.first=='S'
               else (tree.second[u],tree.address,v,u))
        paths[key] += p
    if len(paths)!=4 or any(abs(p-matrix.prob[k])>1e-9 for k,p in paths.items()):
        raise ArithmeticError('Joint disagrees with V4')


def audit_arm(doc,fit,answers,pair_row,locked,arm):
    mode,decoder = arm.split('/')
    (trees,_,_),sig = locked[mode]
    if sig!=pair_row['trace'][mode]['signature'] or doc.uid!=pair_row['id']:
        raise ValueError('Changed conditional policy')
    compiled = []
    for group,tree in zip(doc.groups,trees,strict=True):
        mass = cert.joint(group,fit,tree)
        check_joint(group,fit,tree,mass)
        compiled.append(cert.compile_plan(tree,decoder,mass))
    commitment = study.digest([sig,decoder,[(p.keys,p.essential,p.fixed,p.priority,p.emulator[0],
                                             sorted(p.emulator[1].items())) for p in compiled]])
    # Actual answers are read only in this part.
    totals = Counter()
    seen,imitated,ref = [],[],[]
    offset = 0
    for group,p,tree,logged in zip(doc.groups,compiled,trees,pair_row['trace'][mode]['queries'],strict=True):
        use = {}
        def read(role,i):
            pos = offset+i
            return (answers.semantic if role=='S' else answers.boundary)[pos]
        root = read(tree.first,tree.address)
        child = 'B' if tree.first=='S' else 'S'
        actual = read(child,tree.second[root])
        if logged!=[tree.first,tree.address,list(tree.second),root,actual]:
            raise ValueError('Different response')
        target = getattr(tree,decoder)[2*root+actual]
        ref.extend([list(group[i].span) for i in target])
        totals.update(groups=1,states=len(p.table),three=int(len(p.essential)==3),
                      constant=int(not p.essential),expected_extra=p.expected_extra,
                      expected_mismatch=p.expected_mismatch)
        for method in METHODS:
            calls = []
            def ask(role,i):
                if (role,i) in calls:
                    raise ValueError('Repeated observation')
                calls.append((role,i))
                return read(role,i)
            selected = p.execute(method,ask)
            use[method] = calls
            if method=='imitate':
                imitated.extend([list(group[i].span) for i in selected])
                totals['imitator_missed'] += int(selected!=target)
            elif selected!=target:
                raise ArithmeticError('Exact reproduction failed')
        use['original'] = [(tree.first,tree.address),(child,tree.second[root])]
        if use['skip']!=use['conditional'] or len(use['conditional'])>len(use['prefix']):
            raise ValueError('Invalid prefix comparison')
        for k,calls in use.items():
            totals[k] += len(calls)
            for role,i in calls:
                u,v = answers.costs[offset+i][int(role=='B')]
                totals[k+'_prompt'] += u
                totals[k+'_generated'] += v
        seen.append([use[k] for k in METHODS])
        offset += len(group)
    if ref!=pair_row['pred'][arm] or offset!=len(answers.semantic):
        raise ValueError('Changed parent results')
    for k,j in (('calls','original'),('prompt','original_prompt'),('generated','original_generated')):
        if totals[j]!=pair_row['trace'][mode]['usage'].get(k,0):
            raise ValueError('Different usage')
    return dict(counts=totals,plan=commitment,calls=seen,pred=ref,imitated=imitated)


def work(task):
    name,phase,out = task
    views,data,tables,refs,folds,gold = pilot.paired(name,phase)
    parent = source.ROOT/phase/'pairs'
    sums = v2.read(parent/'scores.json')
    path = parent/name/'rows.json'
    if v2.raw_hash(path)!=sums['models'][name]['rows']:
        raise ValueError('Parent drift')
    pair_rows = v2.read(path)
    terms,counts,rows = [],Counter(),[None]*len(views)
    for f in sorted(set(folds)):
        fit = learn.fitted(data,gold,[j for j,k in enumerate(folds) if k!=f])
        for i,k in enumerate(folds):
            if k!=f:
                continue
            doc,ans = data[i]
            locked = solver.plan(doc,fit)
            arms = {key:audit_arm(doc,fit,ans,pair_rows[i],locked,key) for key in ARMS}
            row,opts = alternatives(doc,fit,ans,refs[i],gold[i])
            counts.update(row)
            terms.extend(opts)
            rows[i] = dict(id=doc.uid,fold=f,arms=arms,opportunity=row,drafts=refs[i]['draft_cost'])
    ceiling = oracle(terms,sum(map(len,gold)))
    path = out/name/'rows.json'
    v2.save(path,dict(rows=rows,oracle=ceiling,opportunity=counts))
    print('AUDIT',name,len(rows),flush=True)
    return name,v2.raw_hash(path)


def summarize(phase,hashes,out):
    views,_,_,_,folds,gold = pilot.inputs(phase)
    w = pilot.weights(folds)
    small = source.MODELS[:-1]
    measured,draws = {},{}
    for name in source.MODELS:
        path = out/name/'rows.json'
        obj = v2.read(path)
        if v2.raw_hash(path)!=hashes[name] or [v['id'] for v in views]!=[r['id'] for r in obj['rows']]:
            raise ValueError('Mismatched documents')
        scores,dist = {},{}
        for arm in ARMS:
            records = [r['arms'][arm] for r in obj['rows']]
            counts = Counter()
            for r in records:
                counts.update(r['counts'])
            orig,samp = pilot.measure([r['pred'] for r in records],gold,w)
            imit,alt = pilot.measure([r['imitated'] for r in records],gold,w)
            scores[arm] = dict(counts=counts,metrics=orig,imitator=imit)
            dist[arm] = samp
            dist[arm+'-imitate'] = alt
            if arm.startswith('open') and (counts['three'] or counts['conditional']!=counts['prefix']
                                            or counts['imitator_missed']):
                raise ArithmeticError('Negative control failed')
        measured[name] = dict(arms=scores,rows=hashes[name],oracle=obj['oracle'],opportunity=obj['opportunity'])
        draws[name] = dist
    totals,summary = {},{}
    for arm in ARMS:
        cnt = Counter()
        for m in small:
            cnt.update(measured[m]['arms'][arm]['counts'])
        totals[arm] = cnt
    # Resample the same text blocks across all models. Retain the ratios of pooled counts.
    matrices = []
    for m in small:
        rows = v2.read(out/m/'rows.json')['rows']
        matrices.append([[r['arms']['free/f1']['counts'].get(k,0) for k in ('prefix','conditional','original')]
                         for r in rows])
    matrix = np.sum(matrices,axis=0)
    boot = w@matrix
    if np.min(boot[:,0])<=0:
        raise ValueError('Undefined ratio')
    summary['conditional_reduction_pct'] = score.summary(100*(1-boot[:,1]/boot[:,0]),
            100*(1-matrix[:,1].sum()/matrix[:,0].sum()),1)
    for key,other in [('vs_open','open/f1'),('vs_imitation','free/f1-imitate')]:
        z = np.mean([draws[m]['free/f1']-draws[m][other] for m in small],axis=0)
        diffs = []
        for m in small:
            x = measured[m]['arms']
            control = x['open/f1']['metrics'] if key=='vs_open' else x['free/f1']['imitator']
            diffs.append(x['free/f1']['metrics']['micro']-control['micro'])
        summary[key] = score.summary(z,float(np.mean(diffs)),2)
    return dict(phase=phase,documents=len(views),blocks=len(set(folds)),models=measured,totals=totals,
                signed=v2.raw_hash(out/'registration.json'),effects=summary,
                gate=all(measured[m]['arms']['free/f1']['counts']['conditional']<
                         measured[m]['arms']['free/f1']['counts']['prefix'] for m in small))


def run(phase,workers):
    out = ROOT/phase
    parent = source.ROOT/phase/'pairs'
    descriptor = v2.read(parent/'registration.json')
    if (descriptor['spec']!=pairs.registration(phase)
            or descriptor['main']!=v2.raw_hash(parent.parent/'scores.json')
            or v2.read(parent/'scores.json')['registration']!=v2.raw_hash(parent/'registration.json')):
        raise ValueError('Different paired run')
    def fingerprint():
        return dict(spec=registration(phase),scores=v2.raw_hash(parent/'scores.json'))
    start = fingerprint()
    v2.save(out/'registration.json',start)
    hashes = pilot.jobs([(m,phase,out) for m in source.MODELS],work,workers)
    report = summarize(phase,hashes,out)
    if start!=fingerprint():
        raise ValueError('Source drift')
    v2.save(out/'scores.json',report)
    print('CHECKED',phase,report['gate'],report['effects'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',required=True,choices=('pilot','train'))
    parser.add_argument('--workers',type=int,default=1)
    args = parser.parse_args()
    run(args.phase,args.workers)
