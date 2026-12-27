"""Evaluate all S × B addresses jointly, then commit a branching policy."""
from math import fsum
from typing import NamedTuple
import numpy as np
from experiments.term_v4 import model, study
from experiments.term_v4.policy import Graph

MODES = ('open', 'sb', 'bs', 'free')


class Tree(NamedTuple):
    first: str
    address: int
    second: tuple
    # Four posterior decisions, indexed by 2*first_bit + second_bit.
    f1: tuple
    map: tuple


def posterior(graph, logits):
    """Batch forward-backward over a common interval lattice."""
    n = len(graph.jump)
    z = np.zeros((n+1,len(logits)))
    for i in reversed(range(n)):
        z[i] = np.logaddexp(z[i+1], logits[:,i] + z[graph.jump[i]])
    flow = np.zeros_like(z)
    flow[0] = 1.
    mu = np.empty_like(logits)
    for i,j in enumerate(graph.jump):
        mu[:,i] = flow[i]*np.exp(logits[:,i] + z[j] - z[i])
        flow[j] += mu[:,i]
        flow[i+1] += flow[i] - mu[:,i]
    if not np.allclose(flow[-1], 1., atol=1e-9, rtol=0.):
        raise ArithmeticError('Unstable lattice')
    return z[0], mu


class Matrix:
    def __init__(self, spans, theta, channels):
        self.graph = Graph(spans)
        self.n = n = len(spans)
        z, prior = self.graph.partition(theta)
        self.mass = fsum(prior)
        h = np.asarray(channels, float)  # interval × truth × S × B
        if not n or h.shape != (n,2,2,2) or not np.all(h>0.) or not np.allclose(
                h.sum(axis=(2,3)), 1., atol=1e-10, rtol=0.):
            raise ValueError('Invalid channels')
        i,j,s,b = np.indices((n,n,2,2)).reshape(4,-1)
        ix = np.arange(len(i))
        hs, hb = h.sum(axis=3)[i,:,s], h.sum(axis=2)[j,:,b]
        same = i == j
        hs[same] = h[i[same],:,s[same],b[same]]
        hb[same] = 1.
        logits = np.tile(np.asarray(theta,float), (len(i),1))
        logits[ix,i] += np.log(hs[:,1]/hs[:,0])
        logits[ix,j] += np.log(hb[:,1]/hb[:,0])
        zz, mu = posterior(self.graph,logits)
        self.prob = (np.exp(zz-z)*hs[:,0]*hb[:,0]).reshape(n,n,2,2)
        self.mu = mu.reshape(n,n,2,2,n)
        self.logits = logits.reshape(n,n,2,2,n)
        if (not np.allclose(self.prob.sum(axis=(2,3)),1.,atol=1e-9,rtol=0.)
                or not np.allclose(np.einsum('ijsb,ijsbk->ijk',self.prob,self.mu),prior,
                                   atol=1e-9,rtol=0.)):
            raise ArithmeticError('Invalid joint outcome probabilities')

    def rewards(self, ratio):
        n = self.n
        dp = np.zeros((n+1,n,n,2,2))
        for i in reversed(range(n)):
            dp[i] = np.maximum(dp[i+1],dp[self.graph.jump[i]]+2*self.mu[...,i]-ratio)
        return dp[0]*self.prob

    def choose(self, reward, mode, fixed=None):
        def next_step(first, locked):
            # Put the first address and its answer first.
            grid = reward if first=='S' else reward.transpose(1,0,3,2)
            grid = grid.sum(axis=3)
            address = int(grid.max(axis=1).sum(axis=1).argmax()) if locked is None else locked
            pair = tuple(map(int,grid[address].argmax(axis=0)))
            value = sum(grid[address,k,u] for u,k in enumerate(pair))
            return float(value), first, address, pair
        if mode=='open':
            i,j = divmod(int(reward.sum(axis=(2,3)).argmax()),self.n)
            return 'S',i,(j,j)
        if mode=='free':
            return max((next_step(k,None) for k in ('S','B')),key=lambda a:a[0])[1:]
        if mode not in ('sb','bs') or fixed is None or fixed.first!='S' or fixed.second[0]!=fixed.second[1]:
            raise ValueError('Expected open comparator')
        if mode=='sb':
            return next_step('S', fixed.address)[1:]
        return next_step('B', fixed.second[0])[1:]

    def branch(self, ratio, rule):
        first, address, seconds = rule
        selected, maps, tp, count, mass = [], [], 0., 0., 0.
        for u,second in enumerate(seconds):
            for v in (0,1):
                key = (address,second,u,v) if first=='S' else (second,address,v,u)
                p = float(self.prob[key])
                marg = self.mu[key]
                ids = self.graph.best(2*marg-ratio)
                selected.append(ids)
                maps.append(self.graph.best(self.logits[key]))
                tp += p*sum(float(marg[j]) for j in ids)
                count += p*len(ids)
                mass += p
        if abs(mass-1.)>1e-9:
            raise ArithmeticError('Impossible branch mass')
        return Tree(first,address,seconds,tuple(selected),tuple(maps)), tp, count


def optimize(matrices, mode, fixed=None):
    if not matrices:
        return (), 0., 0.
    mass = fsum(m.mass for m in matrices)
    ratio = 0. if fixed is None else fixed[1]
    seen = set()
    while True:
        chosen = []
        for i,m in enumerate(matrices):
            rule = m.choose(m.rewards(ratio), mode, None if fixed is None else fixed[0][i])
            chosen.append(m.branch(ratio,rule))
        numerator = 2*fsum(a[1] for a in chosen)
        denom = mass+fsum(a[2] for a in chosen)
        value = numerator/denom
        if fixed is not None or abs(value-ratio)<=1e-11:
            return tuple(x[0] for x in chosen), ratio, value
        if ratio in seen or value<ratio:
            raise ArithmeticError('Unstable parameter')
        seen.add(ratio)
        ratio = value


def plan(doc, fit):
    if doc.uid in fit.train_ids or fit.variant!='full':
        raise ValueError('Invalid fitted parameters')
    matrices = []
    for group in doc.groups:
        logits = [sum(v*fit.weights.get(k,0.) for k,v in model.features(x,'full').items()) for x in group]
        channels = [fit.joint.get(x.source, np.full((2,2,2),.25)) for x in group]
        matrices.append(Matrix([x.span for x in group], logits, channels))
    op = optimize(matrices,'open')
    result = dict(open=op, sb=optimize(matrices,'sb',op), bs=optimize(matrices,'bs',op),
                  free=optimize(matrices,'free'))
    if any(v[2]<op[2]-1e-9 or v[2]>result['free'][2]+1e-9 for v in result.values()):
        raise ArithmeticError('Violated inclusion of feasible trees')
    return {k:(v,study.digest([doc.uid,k,v])) for k,v in result.items()}


def execute(doc, mode, committed, ask):
    (trees,ratio,value),signature = committed
    if signature!=study.digest([doc.uid,mode,committed[0]]):
        raise ValueError('Changed plan')
    offset, log, pred = 0, [], {'f1':[], 'map':[]}
    for group,t in zip(doc.groups,trees,strict=True):
        if t.first not in ('S','B') or not all(0<=j<len(group) for j in (t.address,*t.second)):
            raise ValueError('Unexpected address')
        u = ask(t.first, offset+t.address)
        if u not in (0,1):
            raise ValueError('Unknown first bit')
        j = t.second[u]
        v = ask('B' if t.first=='S' else 'S',offset+j)
        if v not in (0,1):
            raise ValueError('Unknown second bit')
        for d in pred:
            pred[d].extend([list(group[i].span) for i in getattr(t,d)[2*u+v]])
        log.append([t.first,t.address,list(t.second),u,v])
        offset += len(group)
    return pred, dict(signature=signature,parameter=ratio,utility=value,queries=log)
