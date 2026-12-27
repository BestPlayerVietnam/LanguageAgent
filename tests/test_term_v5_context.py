"""Paired context contracts using artificial V3 ledgers in both native formats."""
import unittest
import numpy as np
import test_term_v3_bio as synthetic
from test_term_v5 import fixture
from experiments.term_v5 import controller, history, context, pathways, stable
from experiments.term_v4 import model


class Context(unittest.TestCase):
    def test_native_formats(self):
        stub = synthetic.TestPairing()
        stub.setUp()
        parent,raw = stub.make_source()
        row,records = synthetic.paired(stub.view,stub.groups,parent,raw,stub.editor)
        doc = model.public(stub.view,stub.groups,{s:'X' for s in stub.view['tokens']})
        table = history.book(stub.view,doc)
        for obj,data in [(parent,raw),(row,records)]:
            signals,lens = context.extract(table,obj,data)
            self.assertLess(lens['short'],lens['pad'])
            self.assertEqual(lens['real'],lens['mask'])
            for order in context.ORDERS:
                self.assertEqual(set(signals[order]),set(context.LEVELS))
                self.assertEqual(len(signals[order]['short']),len(model.flatten(doc)))
            k = context.key('pad','NY')
            ref = obj['groups'][0]['table'][k]['N']['ref']
            data[ref]['prompt_tokens'] += 1
            with self.assertRaises(ValueError):
                context.extract(table,obj,data)

    def test_missing_counts_and_order(self):
        table,d,fit,ans = fixture()
        b = controller.base(d,fit,ans.semantic)
        columns = {s:np.ones(6) for s in context.LEVELS}
        columns['pad'] = None
        r = context.test_one(table,b,ans,columns,np.ones(history.DIM+1))
        self.assertEqual(r['failed'],['pad'])
        self.assertEqual(r['pred']['pad/closed/f1'],[])
        self.assertEqual(set(r['pred']),set(context.ARMS))
        self.assertEqual(r['pred']['real/closed/f1'],r['pred']['shuffle/closed/f1'])
        rows = [dict(orders={k:r for k in context.ORDERS})]
        points,dist,aux = context.summarize(rows,[{(0,1)}],np.ones((3,1),int))
        self.assertEqual(aux['common'],0)
        self.assertEqual(aux['failed_by_level']['pad'],2)
        self.assertEqual(points['pad/read/f1'],0.)
        self.assertEqual(len(dist['short/read/f1']),3)

    def test_locked_addresses(self):
        table,d,fit,ans = fixture()
        b = controller.base(d,fit,ans.semantic)
        beta = np.linspace(-1.,1.,history.DIM)
        locks = stable.lock(table,b,beta)
        pred,trace = stable.apply(d,locks,ans)
        old,_ = controller.play(table,b,beta,'blind_write',ans.boundary.__getitem__)
        self.assertEqual(pred['hold/f1'],old['f1'])
        self.assertEqual(pred['hold/map'],old['map'])
        for arm in locks:
            self.assertEqual(len(trace[arm]['calls']),len(d.groups))

    def test_signed_changes(self):
        data = {'A':{'counts':{'tp':-3,'fp':-1}},'B':{'counts':{'tp':2,'fp':0}}}
        self.assertEqual(dict(pathways.aggregate(data,['A','B'])),{'tp':-1,'fp':-1})
