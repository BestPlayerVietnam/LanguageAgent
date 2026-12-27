import unittest
from itertools import product, permutations
from types import SimpleNamespace
import numpy as np
from experiments.term_decision_audit import certificate as c, run
from experiments.term_pairs.solver import Tree
from experiments.term_v4.model import Item


def brute(table,weights,order=None):
    if len(set(table.values()))==1:
        return 0
    mixed = [i for i in range(len(next(iter(table)))) if len({x[i] for x in table})==2]
    choices = mixed if order is None else order[:1]
    return sum(weights[x] for x in table)+min(
        sum(brute({x:v for x,v in table.items() if x[i]==b},weights,
                  None if order is None else order[1:]) for b in (0,1)) for i in choices)


class CertificateTests(unittest.TestCase):
    def test_all_partitions_and_orders(self):
        for branches in [(1,2),(1,1)]:
            n = len(set(branches))+1
            universe = list(product((0,1), repeat=n))
            for leaves in product(((),(0,),(1,),(0,1)),repeat=4):
                t = Tree('S',0,branches,leaves,leaves)
                w = {x:(k+1)**2 for k,x in enumerate(universe)}
                p = c.compile_plan(t,'map',{x:v/sum(w.values()) for x,v in w.items()})
                want = {x:leaves[2*x[0]+x[1+x[0] if n==3 else 1]] for x in universe}
                self.assertEqual(p.table,want)
                self.assertEqual(len(p.essential)==3,
                                 n==3 and leaves[0]!=leaves[1] and leaves[2]!=leaves[3])
                costs = {'prefix':0,'conditional':0}
                for x in universe:
                    for m in costs:
                        asked = []
                        def read(role,i):
                            self.assertNotIn(i,asked)
                            asked.append(i)
                            return x[i]
                        self.assertEqual(p.execute(m,read),want[x])
                        costs[m] += w[x]*len(asked)
                self.assertEqual(costs['prefix'],min(brute(want,w,o) for o in permutations(range(n))))
                self.assertEqual(costs['conditional'],brute(want,w))
                if len(p.essential)==3:
                    uniform = c.compile_plan(t,'f1',dict.fromkeys(universe,1/8))
                    self.assertEqual(uniform.expected_mismatch,.25)

    def test_observations_and_corruption(self):
        y = ((),(0,),(1,),(2,))
        t = Tree('B',1,(0,1),y,y)
        mass = dict.fromkeys(product((0,1),repeat=3),1/8)
        p = c.compile_plan(t,'f1',mass)
        for k in ('skip','conditional'):
            data = {('B',1):1,('S',1):0}
            self.assertEqual(p.execute(k,lambda r,i:data.pop((r,i))),(1,))
            self.assertFalse(data)
        for k in run.METHODS:
            with self.assertRaises(ValueError):
                p.execute(k,lambda *a:2)
        for v in (0.,float('nan'),.5):
            with self.assertRaises(ValueError):
                c.compile_plan(t,'map',mass|{(0,0,0):v})

    def test_joint_with_conflicts_and_shared_channels(self):
        group = [Item((0,2),'x',(),0.),Item((1,3),'z',(),0.),Item((2,4),'w',(),0.)]
        h = np.array([[[.5,.1],[.3,.1]],[[.05,.05],[.3,.6]]])
        fit = SimpleNamespace(weights={('bias',):.1},joint={'x':h,'z':.375-h*.5})
        for r,v in product(('B','S'),[(0,1),(1,0),(0,0),(1,2)]):
            t = Tree(r,0,v,(),())
            mass = c.joint(group,fit,t)
            run.check_joint(group,fit,t,mass)
            valid = [y for y in product((0,1),repeat=3) if not y[1] or not(y[0] or y[2])]
            norm = sum(np.exp(.1*sum(y)) for y in valid)
            for x,prob in mass.items():
                target = dict(zip(c.inputs(t),x))
                tot = 0.
                for y in valid:
                    z = np.exp(.1*sum(y))/norm
                    for i,g in enumerate(group):
                        ch = fit.joint.get(g.source,np.full((2,2,2),.25))
                        z *= sum(ch[y[i],s,b] for s,b in product((0,1),repeat=2)
                                 if target.get(('S',i),s)==s and target.get(('B',i),b)==b)
                    tot += z
                self.assertAlmostEqual(prob,tot)

    def test_fractional_oracle(self):
        opts = [[(0,0),(1,3),(2,9)],[(0,0),(2,2)],[(1,12),(0,0)]]
        direct = max(200*sum(a for a,b in x)/(5+sum(b for a,b in x)) for x in product(*opts))
        self.assertAlmostEqual(run.oracle(opts,5),direct)
        self.assertEqual(run.oracle([[(0,1)]],1),0)
        with self.assertRaises(ValueError):
            run.oracle([],0)
