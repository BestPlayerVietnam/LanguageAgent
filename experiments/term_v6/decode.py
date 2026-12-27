"""One CRF for the four policies. Catalog restriction is only a final decision mask."""
from collections import Counter
from dataclasses import dataclass
from math import fsum
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from experiments.term_v4 import model, policy
from .route import MODES


@dataclass(frozen=True)
class Representation:
    graph: policy.Graph
    features: tuple
    existing: tuple


def represent(x,semantic,pair):
    if len(semantic)!=len(x.items) or any(t not in (0,1) for t in semantic):
        raise ValueError('Mismatched semantic signal')
    bits = {u.span:t for u,t in zip(x.items,semantic,strict=True)}
    proposals = {z.interval() for messages in pair for z in messages if z.value}
    spans = tuple(sorted(set(x.catalog)|proposals))
    graph = policy.Graph(spans)
    if any(a<0 or b>len(x.words) for a,b in spans):
        raise ValueError('Invalid span')
    extra = model.c_values(x.words,spans) if proposals-set(x.catalog) else {}
    records = []
    for s in spans:
        if s in x.catalog:
            item = x.catalog[s]
        else:
            l,r = s
            item = model.Item(s,'new',x.tags[l:r],extra[s])
        d = model.features(item,'full')
        if s in bits:
            d['semantic',item.source,bits[s]] = 1.
        matches = []
        for j,messages in enumerate(pair):
            evidence = Counter()
            for a in messages:
                if a.pos==s[a.side]+(1-a.side):
                    label = 'no' if not a.value else ('yes' if a.interval()==s else 'other')
                    evidence['reply',j,a.side,label] += 1
            d.update(evidence)
            matches.append(any(a.interval()==s for a in messages))
        if all(matches):
            d['agreement',] = 1.
        records.append(d)
    return Representation(graph,tuple(records),tuple(s in x.catalog for s in spans))


def fit(examples):
    idx,rows,cols,data,labels,spans = {},[],[],[],[],[]
    offset = 0
    for representations,y in examples:
        if set(representations)!=set(MODES):
            raise ValueError('Missing training mode')
        for mode in MODES:
            r = representations[mode]
            for s,record in zip(r.graph.spans,r.features,strict=True):
                spans.append((offset+s[0],offset+s[1]))
                for f,value in record.items():
                    rows.append(len(labels))
                    cols.append(idx.setdefault(f,len(idx)))
                    data.append(value)
                labels.append(int(s in y))
            offset += max((s[1] for s in r.graph.spans),default=0)
    if not labels:
        raise ValueError('No training examples')
    design = csr_matrix((data,(rows,cols)),shape=(len(labels),len(idx)))
    gold = np.array(labels,float)
    graph = policy.Graph(spans)
    def loss(w):
        logits = design@w
        z,mu = graph.partition(logits.tolist())
        val = (z-gold@logits)/len(MODES)+.5*w.dot(w)
        return val,design.T@(np.asarray(mu)-gold)/len(MODES)+w
    opt = minimize(loss,np.zeros(len(idx)),method='L-BFGS-B',jac=True,
                   options={'maxiter':1500,'ftol':1.e-11})
    if not opt.success or not np.isfinite(opt.fun):
        raise ArithmeticError(opt.message)
    return {f:float(opt.x[i]) for f,i in idx.items()}


def fractional(graph,mu,mass):
    if not len(mu):
        return ()
    if not 0<sum(mu)<=mass+1.e-8:
        raise ValueError('Inconsistent marginals')
    ratio = 0.
    seen = set()
    while ratio not in seen:
        seen.add(ratio)
        chosen = graph.best([2*p-ratio for p in mu])
        new = 2*fsum(mu[i] for i in chosen)/(mass+len(chosen))
        if abs(new-ratio)<=1.e-11:
            return chosen
        if new<ratio:
            raise ArithmeticError('Non-monotone objective')
        ratio = new
    raise ArithmeticError('Did not converge')


def predict(r,weights):
    logits = [sum(v*weights.get(k,0.) for k,v in rec.items()) for rec in r.features]
    mu = r.graph.partition(logits)[1]
    mass = fsum(mu)
    pred = {}
    for kind in ('open','closed'):
        index = [i for i,f in enumerate(r.existing) if f or kind=='open']
        graph = policy.Graph([r.graph.spans[i] for i in index])
        for obj,pick in [('map',graph.best([logits[i] for i in index])),
                         ('f1',fractional(graph,[mu[i] for i in index],mass))]:
            pred[kind+'/'+obj] = [list(graph.spans[j]) for j in pick]
    return pred
