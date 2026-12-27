"""Learn an additive history term by stacked sequence prediction on disjoint blocks."""
import numpy as np
from scipy.optimize import minimize
from experiments.term_v4 import policy, model
from . import controller


def fit_offset(samples):
    """Samples are (public document, gold, features, held-out logits)."""
    design, logits, labels, spans, uids = [],[],[],[],set()
    offset = 0
    for doc,gold,x,base in samples:
        if doc.uid in uids:
            raise ValueError('Duplicate calibration input')
        uids.add(doc.uid)
        ordered = sorted(gold)
        if any(b>c for (_,b),(c,_) in zip(ordered,ordered[1:])):
            raise ValueError('Nonflat gold')
        flat = model.flatten(doc)
        if len(flat)!=len(base) or len(flat)!=len(x) or x.ndim!=2:
            raise ValueError('Shape mismatch')
        spans.extend((offset+a,offset+b) for a,b in (item.span for item in flat))
        if flat:
            offset += max(t.span[1] for t in flat)
        labels.extend(int(t.span in gold) for t in flat)
        design.append(x)
        logits.extend(base)
    if not labels:
        raise ValueError('Empty calibration set')
    grid = policy.Graph(spans)
    y = np.asarray(labels,float)
    x = np.vstack(design)
    a = np.asarray(logits,float)
    def loss(beta):
        t = a+x@beta
        z,mu = grid.partition(t.tolist())
        return z-y@t+.5*(beta@beta), x.T@(np.asarray(mu)-y)+beta
    res = minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
                   options={'ftol':1e-12,'gtol':1e-7})
    if not res.success or not np.isfinite(res.fun):
        raise ArithmeticError(str(res.message))
    return res.x


def inside(folds, outer):
    blocks = sorted(set(folds)-{outer})
    if len(blocks)<2 or outer not in folds:
        raise ValueError('Need at least three blocks')
    for index in (0,1):
        held = set(blocks[index::2])
        yield ([i for i,f in enumerate(folds) if f!=outer and f not in held],
               [i for i,f in enumerate(folds) if f in held])


def fitted(data,gold,ids):
    return model.fit([(*data[i],gold[i]) for i in ids])


def stack_inputs(data,tables,gold,folds,outer):
    train_ids = [i for i,f in enumerate(folds) if f!=outer]
    stack, journal = {}, []
    for train_set,valid_set in inside(folds,outer):
        fit = fitted(data,gold,train_set)
        journal.append(dict(train=train_set,valid=valid_set))
        for i in valid_set:
            doc,ans = data[i]
            first = controller.base(doc,fit,ans.semantic)
            if i in stack:
                raise ValueError('Repeated inner holdout')
            stack[i] = (doc,gold[i],*controller.example(tables[i],first,ans))
    if sorted(stack)!=train_ids:
        raise ValueError('Wrong stack')
    return fitted(data,gold,train_ids), stack, journal


def train(data,tables,gold,folds,outer):
    fit,stack,journal = stack_inputs(data,tables,gold,folds,outer)
    return fit, fit_offset([stack[i] for i in sorted(stack)]), journal
