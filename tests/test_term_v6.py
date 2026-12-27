from itertools import product
from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from experiments.term_v4 import model, policy
from experiments.term_v6 import analysis, decode, route, study, bank


def example(i):
    tokens = ['a','b','c','d']
    doc = model.Public(str(i),((model.Item((0,2),'K',('N','V'),1.),),
                               (model.Item((2,4),'A',('N','V'),1.),)))
    return route.public(doc,{'id':str(i),'tokens':tokens},dict(zip(tokens,'NVNV')))


def bank_fixture():
    return [[[v,12,3] for v in values] for values in ((3,2,0,4),(1,1,1,3))]


class Policies(TestCase):
    def test_only_a_complete_double_replay_can_admit_extension(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root/'pilot'
            registration = root/'reg.json'
            bank.save(registration,{'study':'fixture'})
            bank.save(p/'registration.json',{'id':1})
            for m in bank.MODELS:
                bank.save(p/m/'rows.json',{'id':m})
            report = dict(phase='pilot',models=dict.fromkeys(bank.MODELS),documents=len(bank.PILOT),
                rows={m:bank.sha(p/m/'rows.json') for m in bank.MODELS},
                primary={k:dict(family=4,bonferroni95=[.1,.2]) for k in study.PRIMARY},
                inputs=bank.sha(p/'registration.json'),pass_quality=True)
            bank.save(p/'scores.json',report)
            with patch.object(bank,'ROOT',root),patch.object(analysis,'REG',registration), \
                    patch.object(analysis,'inputs_signature',return_value={'id':1}):
                with self.assertRaises(FileNotFoundError):
                    analysis.gate()
                bank.save(p/'audited.json',dict(phase='pilot',registration=bank.sha(registration),
                          passes=2,scores=bank.sha(p/'scores.json')))
                analysis.gate()
                (p/bank.MODELS[-1]/'rows.json').write_text('{}')
                with self.assertRaises(ValueError):
                    analysis.gate()

    def setUp(self):
        self.x = example(0)
        self.plan = (route.Address(0,1,2,1),route.Address(0,3,4,4))

    def test_blind_address_and_fallback(self):
        t = bank_fixture()
        for key in route.MODES:
            calls = []
            def lookup(side,pos):
                calls.append((side,pos))
                return t[side][pos-1]
            messages,trace = route.follow(self.x,self.plan,key,lookup)
            self.assertEqual(len(calls),4)
            self.assertEqual(calls[:2],[(0,1),(0,3)])
            self.assertEqual(calls[2],(1,{'fixed':1,'original':2}.get(key,3)))
            self.assertEqual(calls[3],(1,4))
            self.assertEqual(trace['order'],calls)
            self.assertEqual(len(messages[1]),0 if key=='first' else 2)
        t[0][0][0] = 4
        for key,expected in [('fixed',1),('original',2),('feedback',4)]:
            _,trace = route.follow(self.x,self.plan,key,lambda s,p:t[s][p-1])
            self.assertEqual(trace['order'][2],(1,expected))

    def test_new_span_can_bridge_groups(self):
        reps,traces,cnt = study.expose(self.x,self.plan,(1,1),bank_fixture())
        r = reps['feedback']
        self.assertIn((0,3),r.graph.spans)
        self.assertEqual(cnt['switched'],1)
        self.assertEqual(cnt['returned'],1)
        high = {('agreement',):100.}
        pred = decode.predict(r,high)
        self.assertEqual(pred['open/f1'],[[0,3]])
        for key,val in pred.items():
            if 'closed' in key:
                self.assertLessEqual(set(map(tuple,val)),set(self.x.catalog))
            self.assertTrue(all(b<=c for (a,b),(c,d) in zip(val,val[1:])))
        self.assertEqual(traces['feedback'],traces['first'])
        self.assertNotEqual(reps['feedback'].features,reps['first'].features)

    def test_mask_is_decision_only(self):
        g = policy.Graph(((0,2),(0,3),(2,3)))
        r = decode.Representation(g,({('a',):1.},{('b',):1.},{('c',):1.}),(True,False,True))
        for logits in product((-1.,1.,3.),repeat=3):
            mu = g.partition(logits)[1]
            out = decode.predict(r,{(k,):v for k,v in zip('abc',logits)})
            for k,options in [('open',[(),(0,),(1,),(2,),(0,2)]),('closed',[(),(0,),(2,),(0,2)])]:
                idx = [g.spans.index(tuple(x)) for x in out[k+'/f1']]
                ratio = lambda seq:2*sum(mu[i] for i in seq)/(len(seq)+sum(mu))
                self.assertAlmostEqual(ratio(idx),max(map(ratio,options)))

    def test_fold_safety_and_gates(self):
        tr,te,parts = study.partitions(['a','b','a','c','d'],'a')
        self.assertEqual(te,[0,2])
        self.assertEqual(sorted(parts[0]+parts[1]),tr)
        with self.assertRaises(ValueError):
            list(route.plans([(self.x,set(),bank_fixture())],[self.x]))
        row = dict(pass_quality=True,primary={k:dict(family=4,bonferroni95=[.1,.2]) for k in study.PRIMARY})
        self.assertTrue(analysis.passed(row))
        for k,r in row['primary'].items():
            r['bonferroni95'][0] = 0.
            row['pass_quality'] = False
            self.assertFalse(analysis.passed(row))
            r['bonferroni95'][0] = .1
        with self.assertRaises(ValueError):
            analysis.passed(row)

    def test_nested_fit_has_no_access_to_heldout_targets(self):
        xs = [example(i) for i in range(6)]
        answers = [model.Answers((1,0),(0,1),(((10,3),(10,3)),)*2) for _ in xs]
        tables = [bank_fixture() for _ in xs]
        labels = [{(0,3)} if i%2 else {(0,2)} for i in range(6)]
        def fit():
            return study.calculate(xs,answers,tables,labels,['a','a','b','b','c','c'],[(12,5)]*6)
        rows = fit()
        labels[0:2] = [{(2,4)},set()]
        again = fit()
        for i in (0,1):
            for k in ('pred','plan','queries','trained'):
                self.assertEqual(rows[i][k],again[i][k])
        report = study.evaluate(dict.fromkeys(bank.MODELS,again),labels,['a','a','b','b','c','c'])
        self.assertEqual(len(report['means']),18)
        self.assertEqual(len(report['secondary']),7)
        self.assertEqual(set(report['primary']),set(study.PRIMARY))
