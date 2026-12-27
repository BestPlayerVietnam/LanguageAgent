"""Cross-fitted address selection. Only follow() can access an evaluation reply."""
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from experiments import term_boundary_screen as screen
from experiments.term_v4 import model, study
from .bank import allowed

MODES = ('fixed','original','feedback','first')


@dataclass(frozen=True)
class Public:
    doc: model.Public
    words: tuple
    tags: tuple
    items: tuple
    catalog: dict


def public(doc,view,forms):
    if view['id']!=doc.uid:
        raise ValueError('Different text')
    words = tuple(view['tokens'])
    items = tuple(model.flatten(doc))
    cat = {x.span:x for x in items}
    if len(cat)!=len(items) or any(not 0<=a<b<=len(words) for a,b in cat):
        raise ValueError('Bad catalog')
    return Public(doc,words,tuple(forms[w] for w in words),items,cat)


def span(side,pos,answer):
    # external coordinates start at 1 and include both ends
    return (answer-1,pos) if side else (pos-1,answer)


def features(x,side,pos,answer):
    a,b = span(side,pos,answer)
    origin = x.catalog[a,b].source if (a,b) in x.catalog else None
    return (('width',side,b-a),('morph',side,x.tags[a],x.tags[b-1]),('source',side,origin))


def examples(x,table):
    # Reserved for training folds. No inference-time access to the full bank.
    for side,values in enumerate(table):
        for pos,(target,_,_) in enumerate(values,1):
            if target:
                yield x,side,pos,target


def conditional_fit(training):
    # Conditional MLE over the entire directional support of each address.
    starts = []
    cols,idx,labels = [],{},[]
    for x,side,pos,target in training:
        starts.append(len(cols)//3)
        dest = allowed(len(x.words),side,pos)
        labels.append(starts[-1]+dest.index(target))
        for end in dest:
            cols.extend(idx.setdefault(f,len(idx)) for f in features(x,side,pos,end))
    if not starts:
        # The L2 prior alone has its unique maximum at zero.
        return {}
    a = csr_matrix((np.ones(len(cols)),np.array(cols),np.arange(0,len(cols)+1,3)),
                   shape=(len(cols)//3,len(idx)))
    start = np.array(starts)
    length = np.diff(np.append(start,a.shape[0]))
    def fun(w):
        logits = a@w
        z = np.maximum.reduceat(logits,start)
        scaled = np.exp(logits-np.repeat(z,length))
        norm = np.add.reduceat(scaled,start)
        loss = .5*w.dot(w)+np.sum(z+np.log(norm)-logits[labels])
        grad = scaled/np.repeat(norm,length)
        grad[labels] -= 1.
        return loss,a.T@grad+w
    fit = minimize(fun,np.zeros(a.shape[1]),method='L-BFGS-B',jac=True,
                   options={'maxiter':1500,'ftol':1.e-10})
    if not fit.success or not np.isfinite(fit.fun):
        raise ArithmeticError(fit.message)
    return {f:float(fit.x[i]) for f,i in idx.items()}


class Address(NamedTuple):
    side: int
    start: int
    original: int
    fixed: int


def schedule(x,probs,weights):
    action = screen.select(screen.utilities(probs),[len(g) for g in x.doc.groups])
    rows = []
    for k,side in action:
        l,r = x.items[k].span
        pos,other = (r,l+1) if side else (l+1,r)
        def utility(j):
            return sum(weights.get(f,0.) for f in features(x,side,pos,j))
        best = max(allowed(len(x.words),side,pos),key=utility)
        rows.append(Address(side,pos,other,best))
    return tuple(rows)


def plans(train,test):
    """train contains (public, gold, bank). test contains public objects only."""
    if not train or not test or {x.doc.uid for x,_,_ in train}&{x.doc.uid for x in test}:
        raise ValueError('Invalid address fold')
    features_idx = {}
    a = [u for x,_,_ in train for u in x.items]
    b = [u for x in test for u in x.items]
    labels = [int(l is not None)+2*int(r is not None) for x,gold,_ in train
              for l,r in screen.targets(x.items,gold)[1]]
    design = screen.matrix(a,range(len(a)),features_idx,True)
    obs = screen.matrix(b,range(len(b)),features_idx,False)
    probs = screen.regression(design,labels,4,obs)
    weights = conditional_fit(t for x,_,table in train for t in examples(x,table))
    off = 0
    for x in test:
        n = len(x.items)
        yield schedule(x,probs[off:off+n],weights)
        off += n


class Answer(NamedTuple):
    side: int
    pos: int
    value: int

    def interval(self):
        return span(*self) if self.value else None


def follow(x,plan,mode,lookup):
    if mode not in MODES or len(plan)!=len(x.doc.groups):
        raise ValueError('Invalid program')
    calls = []
    def read(side,pos):
        legal = allowed(len(x.words),side,pos)
        k,p,g = lookup(side,pos)
        if type(k)!=int or (k!=0 and k not in legal) or min(p,g)<=0:
            raise ValueError('Illegal observation')
        calls.append((side,pos,p,g))
        return Answer(side,pos,k)
    signature = study.digest((x.doc.uid,plan))
    left = [read(a.side,a.start) for a in plan]
    right = []
    for a,z in zip(plan,left,strict=True):
        if mode=='original':
            dest = a.original
        elif mode=='fixed':
            dest = a.fixed
        else:
            dest = z.value or a.fixed
        b = read(1-a.side,dest)
        if mode!='first':
            right.append(b)
    trace = dict(plan=signature,order=[(s,p) for s,p,_,_ in calls],
                 prompt=sum(p for _,_,p,_ in calls),generated=sum(g for _,_,_,g in calls))
    return (tuple(left),tuple(right)),trace
