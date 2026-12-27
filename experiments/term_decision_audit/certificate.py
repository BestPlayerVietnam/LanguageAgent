"""Exact evaluation of a two-question plan with a set-valued result."""
from dataclasses import dataclass
from itertools import permutations, product, combinations
from math import exp, fsum, log, isfinite
from collections import defaultdict
import numpy as np
from experiments.term_v4 import model, policy


def inputs(tree):
    other = {'S':'B', 'B':'S'}[tree.first]
    return tuple(dict.fromkeys([(tree.first,tree.address)]+[(other,i) for i in tree.second]))


def decisions(tree,decoder):
    names = inputs(tree)
    leaves = getattr(tree,decoder)
    if len(leaves)!=4 or len(names) not in (2,3) or decoder not in ('map','f1'):
        raise ValueError('Not a two-question plan')
    table = {}
    for bits in product((0,1),repeat=len(names)):
        bit = bits[0]
        u = bits[1 if len(names)==2 else 1+bit]
        table[bits] = leaves[2*bit+u]
    return table


def joint(group,fit,tree):
    """Marginalize the V4 interval posterior, including dependence within a span."""
    names = inputs(tree)
    g = policy.Graph([x.span for x in group])
    logits = [sum(v*fit.weights.get(k,0.) for k,v in model.features(x,'full').items()) for x in group]
    z = g.partition(logits)[0]
    p = {}
    for bits in product((0,1), repeat=len(names)):
        evidence = defaultdict(dict)
        for (role,i),b in zip(names,bits,strict=True):
            if not 0<=i<len(group):
                raise ValueError('Outside component')
            evidence[i][role] = b
        bias,offset = list(logits),0.
        for i,b in evidence.items():
            h = fit.joint.get(group[i].source)
            if h is None:
                h = np.full((2,2,2),.25)
            if len(b)==2:
                p0,p1 = h[:,b['S'],b['B']]
            elif 'S' in b:
                p0,p1 = h[:,b['S'],:].sum(axis=1)
            else:
                p0,p1 = h[:,:,b['B']].sum(axis=1)
            offset += log(float(p0))
            bias[i] += log(float(p1/p0))
        p[bits] = exp(offset + g.partition(bias)[0] - z)
    if not all(isfinite(v) and v>0 for v in p.values()) or abs(fsum(p.values())-1.)>1e-9:
        raise ArithmeticError('Joint distribution')
    return p


def flip(bits,i):
    return bits[:i]+(1-bits[i],)+bits[i+1:]


def relevant(table):
    n = len(next(iter(table)))
    return tuple(i for i in range(n) if any(flip(x,i) in table and
                 table[x]!=table[flip(x,i)] for x in table))


def query(table,order,ask,skip=False):
    """Do not call ask unless the result is still ambiguous."""
    possible = table
    for i in order:
        if len(set(possible.values()))==1:
            break
        if skip and i not in relevant(possible):
            continue
        bit = ask(i)
        if bit not in (0,1):
            raise ValueError('Invalid reply')
        possible = {x:y for x,y in possible.items() if x[i]==bit}
    answers = set(possible.values())
    if len(answers)!=1:
        raise ValueError('Uncertified answer')
    return next(iter(answers))


def trials(table,order,bits,skip=False):
    used = []
    def read(i):
        used.append(i)
        return bits[i]
    if query(table,order,read,skip)!=table[bits]:
        raise ArithmeticError('Wrong terminal')
    return tuple(used)


def imitation(table,mass):
    """The Bayes modal two-observation emulator, optimal only for exact agreement."""
    def test(pair):
        result = defaultdict(lambda:defaultdict(float))
        for x,d in table.items():
            result[x[pair[0]],x[pair[1]]][d] += mass[x]
        lookup = {y:max(v,key=v.get) for y,v in result.items()}
        return fsum(max(v.values()) for v in result.values()),pair,lookup
    return max((test(pair) for pair in combinations(range(len(next(iter(table)))),2)),key=lambda t:t[0])


@dataclass(frozen=True)
class Plan:
    keys: tuple
    table: dict
    essential: tuple
    fixed: tuple
    priority: tuple
    emulator: tuple
    expected_extra: float
    expected_mismatch: float

    def execute(self,method,ask):
        def read(i):
            bit = ask(*self.keys[i])
            if bit not in (0,1):
                raise ValueError('Expected binary answer')
            return int(bit)
        if method=='static':
            seen = {i:read(i) for i in self.essential}
            bits = tuple(seen.get(j,0) for j in range(len(self.keys)))
            return self.table[bits]
        if method=='prefix':
            return query(self.table,self.fixed,read)
        if method=='skip':
            return query(self.table,self.priority,read,True)
        if method=='conditional':
            if len(self.essential)<3:
                return query(self.table,self.fixed,read)
            r = read(0)
            x = [r,0,0]
            x[r+1] = read(r+1)
            return self.table[tuple(x)]
        if method=='imitate':
            pair,rules = self.emulator
            return rules[read(pair[0]),read(pair[1])]
        raise ValueError('Unknown protocol')


def compile_plan(tree,decoder,mass):
    """Select all schedules from the original response model before reading a bit."""
    table = decisions(tree,decoder)
    keys = inputs(tree)
    if (set(mass)!=set(table) or not all(isfinite(v) and v>0 for v in mass.values())
            or abs(fsum(mass.values())-1.)>1e-9):
        raise ValueError('Need full support')
    use = relevant(table)
    def cost(order):
        return fsum(mass[x]*len(trials(table,order,x)) for x in table)
    fixed = min(permutations(use),key=cost)
    priority = (0,1,2) if len(use)==3 else fixed
    expected = cost(fixed)
    saving = 0.
    if len(use)==3:
        leaves = getattr(tree,decoder)
        saving = min(fsum(p for x,p in mass.items() if x[0]==0),
                     fsum(p for x,p in mass.items() if x[0]==1),
                     fsum(p for x,p in mass.items() if leaves[x[1]]!=leaves[2+x[2]]))
        if abs(expected-2.-saving)>1e-9:
            raise ArithmeticError('Prefix identity failed')
    best,pair,rules = imitation(table,mass)
    plan = Plan(keys,table,use,fixed,priority,(pair,rules),saving,1.-best)
    for x,target in table.items():
        calls = {}
        for mode in ('static','prefix','conditional','skip','imitate'):
            seen = []
            def lookup(role,addr):
                idx = keys.index((role,addr))
                if idx in seen:
                    raise ValueError('Repeated query')
                seen.append(idx)
                return x[idx]
            decision = plan.execute(mode,lookup)
            if mode!='imitate' and decision!=target:
                raise ArithmeticError('Different prediction under a possible response')
            calls[mode] = seen
        if (len(calls['conditional'])>min(len(calls['prefix']),2)
                or calls['skip']!=calls['conditional'] or len(calls['imitate'])!=2):
            raise ArithmeticError('Broken dominance')
    return plan
