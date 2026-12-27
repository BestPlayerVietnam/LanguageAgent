"""Exact interval inference and one-step contingent plans. No replies or labels here."""
from bisect import bisect_left
from dataclasses import dataclass
from math import exp, isfinite, log, log1p, fsum
from typing import NamedTuple


class Graph:
    """All compatible subsets, including the empty set. Offsets are half open."""
    def __init__(self, spans):
        self.spans = tuple(spans)
        if tuple(sorted(set(self.spans))) != self.spans or any(a >= b for a,b in self.spans):
            raise ValueError("Intervals must be unique and sorted")
        starts = [a for a, _ in self.spans]
        self.jump = tuple(bisect_left(starts, b) for _, b in self.spans)

    def partition(self, logits):
        """Suffix log partition and its reverse-mode derivatives (inclusion marginals)."""
        n = len(self.jump)
        if len(logits) != n:
            raise ValueError("Wrong number of potentials")
        z = [0.] * (n + 1)
        for i in reversed(range(n)):
            x, y = z[i+1], logits[i] + z[self.jump[i]]
            z[i] = max(x,y) + log1p(exp(-abs(x-y)))
        flow = [1.] + [0.] * n
        mu = []
        for i, j in enumerate(self.jump):
            take = flow[i] * exp(logits[i] + z[j] - z[i])
            mu.append(take)
            flow[i+1] += flow[i] - take
            flow[j] += take
        if not isfinite(z[0]) or abs(flow[-1] - 1.) > 1e-8:
            raise ArithmeticError("Unstable normalizer")
        return z[0], tuple(mu)

    def best(self, weights):
        """Weighted interval scheduling. Resolve exact ties by skipping the first span."""
        n = len(self.jump)
        if len(weights) != n:
            raise ValueError("Wrong number of weights")
        opt = [0.] * (n + 1)
        for i in reversed(range(n)):
            opt[i] = max(opt[i+1], weights[i] + opt[self.jump[i]])
        selection, i = [], 0
        while i < n:
            if opt[i] > opt[i+1]:
                selection.append(i)
                i = self.jump[i]
            else:
                i += 1
        return tuple(selection)


class Outcome(NamedTuple):
    chance: float
    logits: tuple
    marginals: tuple


@dataclass(frozen=True)
class Choice:
    index: int | None
    outcomes: tuple


class Problem:
    """A question changes one likelihood, hence potentially many interval marginals."""
    def __init__(self, graph, logits, likelihood):
        self.graph = graph
        self.logits = tuple(logits)
        self.mu = graph.partition(self.logits)[1]
        if len(likelihood) != len(self.mu):
            raise ValueError("Wrong number of channels")
        self.base = Choice(None, (Outcome(1., self.logits, self.mu),))
        options = []
        for i, (p0,p1) in enumerate(likelihood):
            if not (0 < p0 < 1 and 0 < p1 < 1):
                raise ValueError("Non-interior channel probability")
            pair = []
            for v0, v1 in ((1-p0, 1-p1), (p0, p1)):
                prob = (1-self.mu[i])*v0 + self.mu[i]*v1
                after = list(self.logits)
                after[i] += log(v1/v0)
                pair.append(Outcome(prob, tuple(after), graph.partition(after)[1]))
            for k, prior in enumerate(self.mu):
                if abs(sum(b.chance*b.marginals[k] for b in pair)-prior) > 1e-8:
                    raise ArithmeticError("Posterior mixture does not recover the prior")
            options.append(Choice(i, tuple(pair)))
        self.options = tuple(options)


class Plan(NamedTuple):
    address: int | None
    # Each entry specifies an entire compatible selection, one per possible response.
    f1: tuple
    map: tuple


def _evaluate(graph, option, ratio):
    selections, tp, size = [], 0., 0.
    for branch in option.outcomes:
        selection = graph.best([2*x-ratio for x in branch.marginals])
        selections.append(selection)
        tp += branch.chance * sum(branch.marginals[i] for i in selection)
        size += branch.chance * len(selection)
    return 2*tp-ratio*size, tp, size, tuple(selections), option


def solve(problems, routes=None):
    """Maximize ratio of expected counts over a *policy*, not realized F1.

    routes=None optimizes all addresses. A tuple fixes them, with None for no bit.
    Both decoders commit to actions for both answers before any B reply is read.
    """
    if routes is not None and (len(routes) != len(problems) or any(
            k is not None and not 0 <= k < len(p.options)
            for k,p in zip(routes, problems, strict=True))):
        raise ValueError("Illegal route")
    candidates = []
    for i,p in enumerate(problems):
        if routes is None:
            if not p.options:
                raise ValueError("No question for empty component")
            candidates.append(p.options)
        else:
            k = routes[i]
            candidates.append((p.base if k is None else p.options[k],))
    mass = fsum(x for p in problems for x in p.mu)
    if not problems:
        return (), 0.
    if not mass > 0.:
        raise ArithmeticError("No mass")
    ratio = 0.
    seen = set()
    while True:
        picked = [max((_evaluate(p.graph, opt, ratio) for opt in options),
                      key=lambda x:x[0]) for p,options in zip(problems,candidates,strict=True)]
        denom = mass + fsum(x[2] for x in picked)
        numer = 2*fsum(x[1] for x in picked)
        residual = numer - ratio*denom
        if abs(residual) <= 1e-11 * denom:
            break
        if residual < 0 or ratio in seen:
            raise ArithmeticError("Failed fractional optimization")
        seen.add(ratio)
        ratio = numer/denom
    plans = []
    for p, (_,_,_,decisions,opt) in zip(problems,picked,strict=True):
        plans.append(Plan(opt.index, decisions, tuple(p.graph.best(o.logits) for o in opt.outcomes)))
    return tuple(plans), numer/denom
