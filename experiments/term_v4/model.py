"""Cross-fitted external semi-Markov model. Language model weights stay frozen."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log, log2
import numpy as np
from .policy import Graph, Problem


@dataclass(frozen=True)
class Item:
    span: tuple
    source: str
    morphology: tuple
    cvalue: float
    route: str = ''


@dataclass(frozen=True)
class Public:
    uid: str
    groups: tuple


@dataclass(frozen=True)
class Answers:
    semantic: tuple
    boundary: tuple
    # Prompt and generation tokens by address, in S,B order.
    costs: tuple


def c_values(tokens, spans):
    """C-value on this unlabelled document. Count all occurrences including nested ones."""
    tokens = tuple(t.casefold() for t in tokens)
    terms = {tokens[a:b] for a,b in spans}
    if not terms:
        return {}
    lengths = sorted(set(map(len, terms)))
    freq = Counter(tokens[i:i+n] for n in lengths for i in range(len(tokens)-n+1)
                   if tokens[i:i+n] in terms)
    nesting = defaultdict(set)
    for term in terms:
        for n in lengths:
            if n >= len(term):
                break
            for i in range(len(term)-n+1):
                small = term[i:i+n]
                if small in terms:
                    nesting[small].add(term)
    scores = {}
    for term in terms:
        others = sorted(nesting[term])
        penalty = sum(freq[t] for t in others)/len(others) if others else 0.
        scores[term] = log2(len(term))*(freq[term]-penalty)
    return {(a,b):scores[tokens[a:b]] for a,b in spans}


def public(view, panels, forms):
    spans = [(x.lo,x.hi) for group in panels for x in group]
    values = c_values(view['tokens'],spans)
    def item(x):
        morph = tuple(forms[t] for t in view['tokens'][x.lo:x.hi])
        return Item((x.lo,x.hi),x.sources,morph,values[x.lo,x.hi])
    groups = tuple(tuple(map(item,g)) for g in panels)
    if any(not g for g in groups) or len(spans) != len(set(spans)):
        raise ValueError("Invalid components")
    return Public(view['id'],groups)


def flatten(doc):
    return [x for group in doc.groups for x in group]


def features(x, variant):
    if variant not in ('full','no_cvalue','no_morph','geometry','judge'):
        raise ValueError("Unknown observation set")
    # Categorical features use no vocabulary or frequency fitted on held-out documents.
    f = {('width', x.span[1]-x.span[0]):1., ('bias',):1.}
    if variant != 'geometry':
        f['source',x.source] = 1.
    if variant in ('full','no_cvalue'):
        f['morph',x.morphology] = 1.
    if variant in ('full','no_morph'):
        f['cvalue',] = x.cvalue
    if variant=='judge':
        if x.route not in ('S','B'):
            raise ValueError("Missing address type")
        f['route',x.route] = 1.
    return f


@dataclass
class Fit:
    variant: str
    weights: dict
    joint: dict
    train_ids: tuple

    def problems(self, doc, semantic=None):
        if doc.uid in self.train_ids:
            raise ValueError("Training document used for prediction")
        if semantic is not None and len(semantic)!=len(flatten(doc)):
            raise ValueError("Wrong number of S observations")
        parsed = []
        offset = 0
        for group in doc.groups:
            logits, channels = [], []
            for item in group:
                theta = sum(value*self.weights.get(k,0.) for k,value in features(item,self.variant).items())
                # Dimensions are truth, S bit, B bit. Only one joint channel per candidate.
                table = self.joint.get(item.source)
                if table is None:
                    table = np.full((2,2,2),.25)
                if self.variant=='judge':
                    if semantic is not None:
                        bit=semantic[offset]
                        if bit not in (0,1):
                            raise ValueError("Invalid routed evidence")
                        evidence=table[:,bit,:] if item.route=='S' else table[:,:,bit]
                        p=evidence.sum(axis=1)
                        theta += log(float(p[1]/p[0]))
                    likelihood=np.full((2,2),.5)
                elif semantic is None:
                    likelihood = table.sum(axis=1)
                else:
                    bit = semantic[offset]
                    if bit not in (0,1):
                        raise ValueError("Bad semantic observation")
                    likelihood = table[:,int(bit),:]
                    norm = likelihood.sum(axis=1)
                    theta += log(float(norm[1]/norm[0]))
                    likelihood = likelihood/norm[:,None]
                logits.append(theta)
                channels.append(tuple(map(float,likelihood[:,1])))
                offset += 1
            parsed.append(Problem(Graph([x.span for x in group]),logits,channels))
        return parsed


def fit(train, variant='full'):
    """Train is an explicit sequence of (public, answered, gold). No test input."""
    from scipy.optimize import minimize
    from scipy.sparse import csr_matrix
    uids = tuple(d.uid for d,_,_ in train)
    if not uids or len(uids)!=len(set(uids)):
        raise ValueError("Empty or duplicated training inputs")
    features_idx, values, rr, cc, y = {}, [], [], [], []
    counts = defaultdict(lambda:np.full((2,2,2),.5))
    spans, offset = [], 0
    for doc,answers,gold in train:
        for x,s,b in zip(flatten(doc),answers.semantic,answers.boundary,strict=True):
            for name,val in features(x,variant).items():
                cc.append(features_idx.setdefault(name,len(features_idx)))
                rr.append(len(y))
                values.append(val)
            hit = int(x.span in gold)
            if s not in (0,1) or b not in (0,1):
                raise ValueError("Missing or invalid reply")
            counts[x.source][hit,int(s),int(b)] += 1
            y.append(hit)
            spans.append((offset+x.span[0],offset+x.span[1]))
        offset = max((z[1] for z in spans),default=offset)
        ordered=sorted(gold)
        if any(b>c for (_,b),(c,_) in zip(ordered,ordered[1:])):
            raise ValueError("Non-flat gold")
    lattice = Graph(spans)
    if not y:
        raise ValueError("Empty training catalog")
    x = csr_matrix((values,(rr,cc)),shape=(len(y),len(features_idx)))
    labels = np.asarray(y,float)

    def loss(w):
        logits = x @ w
        z,mu = lattice.partition(logits.tolist())
        return z - labels@logits + .5*(w@w), x.T @ (np.asarray(mu)-labels)+w

    result = minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
                      options={'ftol':1e-12,'gtol':1e-7})
    if not result.success or not np.isfinite(result.fun):
        raise ArithmeticError(str(result.message))
    weights = {k:float(result.x[i]) for k,i in features_idx.items()}
    joint = {k:v/v.sum(axis=(1,2),keepdims=True) for k,v in counts.items()}
    return Fit(variant,weights,joint,uids)
