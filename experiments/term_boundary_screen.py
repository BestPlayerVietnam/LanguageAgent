"""Cross-fitted diagnostic of addressability, never a downstream inference score."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import logsumexp, softmax
from experiments.term_decision_audit import run as audit
from experiments.term_v4 import model, study

v2 = audit.v2
OUT = audit.ROOT/'screen'
CONTROL = 'prior'
PAIRS = [(z,other) for z in ('S','B') for other in (z+'_prior',CONTROL)]
TASK = Path('docs/term-boundary-screen.md')


def regression(x,y,n,test):
    """Gaussian prior with identity precision. All labels correspond to training rows."""
    y = np.asarray(y,dtype=int)
    if x.shape[0]!=len(y) or not len(y) or np.any(y<0) or np.any(y>=n):
        raise ValueError('Bad train split')
    idx = np.arange(len(y))
    def fun(w):
        logits = x @ w.reshape(-1,n)
        normal = logsumexp(logits,axis=1)
        loss = np.sum(normal-logits[idx,y])+.5*w.dot(w)
        residual = np.exp(logits-normal[:,None])
        residual[idx,y] -= 1.
        return loss,(x.T@residual).ravel()+w
    opt = minimize(fun,np.zeros(x.shape[1]*n),jac=True,method='L-BFGS-B',
                   options=dict(maxiter=1500,ftol=1.e-11))
    if not opt.success:
        raise ArithmeticError(opt.message)
    return softmax(test@opt.x.reshape(-1,n),axis=1)


def matrix(items,ids,features,training):
    rr,cc,v = [],[],[]
    for i,j in enumerate(ids):
        for key,z in model.features(items[j],'full').items():
            if training:
                features.setdefault(key,len(features))
            if key in features:
                rr.append(i)
                cc.append(features[key])
                v.append(z)
    return csr_matrix((v,(rr,cc)),shape=(len(ids),len(features)))


def utilities(p):
    # Labels are encoded as L + 2R.
    if not np.allclose(p.sum(axis=1),1.) or p.shape[1]!=4:
        raise ValueError('Invalid posterior')
    return np.column_stack((p[:,1]+p[:,3],p[:,2]+p[:,3]))


def select(u,sizes):
    if sum(sizes)!=len(u) or any(t<=0 for t in sizes):
        raise ValueError('Misaligned candidate scores')
    actions = []
    pos = 0
    for s in sizes:
        i,end = divmod(int(np.argmax(u[pos:pos+s])),2)
        actions.append((pos+i,end))
        pos += s
    return actions


def feedback(joint,bits,sizes):
    dist = joint.reshape(-1,4,2)
    fixed = select(utilities(dist.sum(axis=2)),sizes)
    obs = dist[np.arange(len(dist)),:,bits]
    given = obs/obs.sum(axis=1,keepdims=True)
    return fixed,select(utilities(given),sizes)


def targets(items,y):
    missing = y-{x.span for x in items}
    maps = [{s[j]:s for s in missing} for j in (0,1)]
    if not all(len(k)==len(missing) for k in maps):
        raise ValueError('Non-unique boundaries in gold')
    return missing,[(maps[0].get(x.span[0]),maps[1].get(x.span[1])) for x in items]


def evaluate(doc,y,decisions):
    missing,truth = targets(model.flatten(doc),y)
    hits = {m:{truth[i][k] for i,k in a}-{None} for m,a in decisions.items()}
    row = Counter(missing=len(missing),groups=len(doc.groups))
    for k,h in hits.items():
        row[k] = len(h)
    for z,b in PAIRS:
        key = z+'-'+b
        row[key+'_gain'] = len(hits[z]-hits[b])
        row[key+'_loss'] = len(hits[b]-hits[z])
        row[key+'_switch'] = sum(i!=j for i,j in zip(decisions[z],decisions[b],strict=True))
    return dict(id=doc.uid,counts=row,plan=study.digest(decisions))


def screen(data,folds,gold,held):
    train = [i for i,f in enumerate(folds) if f!=held]
    test = [i for i,f in enumerate(folds) if f==held]
    docs = [model.flatten(d) for d,a in data]
    if not train or not test or len({d.uid for d,a in data})!=len(data):
        raise ValueError('Bad fold')
    y = [int(l is not None)+2*int(r is not None) for i in train for l,r in targets(docs[i],gold[i])[1]]
    feats = {}
    a = [u for i in train for u in docs[i]]
    b = [u for i in test for u in docs[i]]
    x = matrix(a,range(len(a)),feats,True)
    obs = matrix(b,range(len(b)),feats,False)
    sizes = [len(g) for i in test for g in data[i][0].groups]
    actions = {CONTROL:select(utilities(regression(x,y,4,obs)),sizes)}
    for z,f in [('S','semantic'),('B','boundary')]:
        train_bits = [k for i in train for k in getattr(data[i][1],f)]
        labels = [2*j+k for j,k in zip(y,train_bits,strict=True)]
        joint = regression(x,labels,8,obs)
        bits = [k for i in test for k in getattr(data[i][1],f)]
        actions[z+'_prior'],actions[z] = feedback(joint,bits,sizes)
    g = p = 0
    chosen = {}
    for i in test:
        n = len(data[i][0].groups)
        chosen[i] = {m:[(j-p,k) for j,k in a[g:g+n]] for m,a in actions.items()}
        g += n
        p += len(docs[i])
    return chosen


def work(job):
    m,out = job
    _,data,_,_,folds,gold = audit.pilot.paired(m,'pilot')
    dec = {}
    for held in sorted(set(folds)):
        dec.update(screen(data,folds,gold,held))
    rows = [evaluate(d,gold[i],dec[i]) for i,(d,a) in enumerate(data)]
    path = out/m/'rows.json'
    v2.save(path,rows)
    return m,rows


def calculate(workers):
    if v2.raw_hash(TASK)!='2a9776f0e420701a4570b0f0e173525e964778e90e906971fc6989d0a2da9c11':
        raise ValueError('Different protocol')
    reg = dict(code=v2.raw_hash(Path('experiments/term_boundary_screen.py')),spec=audit.registration('pilot'),
               protocol=v2.raw_hash(TASK),parent=v2.raw_hash(audit.source.ROOT/'pilot'/'scores.json'))
    v2.save(OUT/'registration.json',reg)
    views,_,_,_,folds,_ = audit.pilot.inputs('pilot')
    w = audit.pilot.weights(folds)
    models = audit.source.MODELS
    rows = audit.pilot.jobs([(m,OUT) for m in models],work,workers)
    counts = {}
    ref = v2.read(Path('docs/term-boundary-opportunity.json'))
    for m in models:
        if [r['id'] for r in rows[m]]!=[v['id'] for v in views]:
            raise ValueError('Documents changed')
        counts[m] = sum((r['counts'] for r in rows[m]),Counter())
        if counts[m]['missing']!=ref['models'][m]['missing']:
            raise ValueError('Different denominators')
    pooled = [sum((rows[m][i]['counts'] for m in models[:-1]),Counter()) for i in range(len(views))]
    total = sum(pooled,Counter())
    den = w@np.asarray([r['missing'] for r in pooled])
    if np.min(den)<=0:
        raise ArithmeticError('No missed examples')
    effects = {}
    for z,b in PAIRS:
        diff = np.asarray([r[z]-r[b] for r in pooled])
        effects[z+'-'+b] = audit.score.summary(100*(w@diff)/den,100*diff.sum()/total['missing'],len(PAIRS))
    result = dict(models=counts,total=total,effects=effects,registration=v2.raw_hash(OUT/'registration.json'),
                  rows={m:v2.raw_hash(OUT/m/'rows.json') for m in models},
                  passed=[z for z in ('S','B') if all(effects[z+'-'+b]['bonferroni95'][0]>0
                          for k,b in PAIRS if k==z)])
    v2.save(OUT/'scores.json',result)
    return result


if __name__=='__main__':
    report = calculate(4)
    print(json.dumps({k:v for k,v in report.items() if k in ('total','effects','passed')}))
