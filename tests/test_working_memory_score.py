from unittest import TestCase
import numpy as np
from experiments.working_memory import policy as p,score


class TestMemoryScoring(TestCase):
    def setUp(self):
        self.row = dict(id="fixture",question="альфа")
        self.index = p.search.Index(["альфа","бета"],{})
        self.item = dict(id="fixture",query="бета",first=0,second=1,record="тема|цель",
                         route={"fixed":0,"adaptive":1},usable=True,
                         answers={k:"" for k in p.ARMS})

    def test_checkpoint(self):
        from experiments.working_memory.run import checkpoint
        stamp = dict(sha="x",registration="y",count=72)
        actual = dict(registration="y",received=72)
        self.assertEqual(checkpoint(0,stamp,actual),dict(start=0,received=72,**stamp))
        with self.assertRaises(ValueError):
            checkpoint(0,stamp,dict(actual,registration="z"))

    def test_note_availability(self):
        from experiments.working_memory.diagnostics import compare
        self.item.update(notes="заметка")
        self.item["answers"].update(full="цель",notes="связь")
        miss = dict(self.item,notes="",answers={k:"" for k in p.ARMS})
        key = [dict(pair=[1,0],answer="цель",bridge="связь")]*2
        d = compare([self.item,miss],key,"em")
        self.assertEqual(d["completed"]["n"],1)
        self.assertEqual(d["missing_notes"]["n"],1)
        self.assertEqual(d["lower_if_missing_notes_succeed_pp"],0)

    def test_overflow_is_not_a_completed_note(self):
        from experiments.working_memory.diagnostics import compare
        self.item.update(notes="не вошла в окно")
        d = compare([self.item],[dict(answer="цель",bridge="связь")],"em",{"fixture":97})
        self.assertEqual(d["completed"]["n"],0)
        self.assertEqual(d["missing_notes"]["n"],1)

    def test_interaction(self):
        from experiments.working_memory.evidence import conditional,CONTRASTS
        pairs = np.array([[True,False],[False,True]]*2)
        effects = np.ones((*pairs.shape,len(CONTRASTS))) * pairs[:,:,None]
        out = conditional(effects,pairs,np.array([0,0,1,1]),draws=500)
        self.assertEqual(out["full-retry"]["pair"],[100.,100.,100.])
        self.assertEqual(out["full-retry"]["other"],[0.,0.,0.])
        self.assertEqual(out["full-retry"]["difference"],[100.,100.,100.])

    def test_registration(self):
        score.verify_row(self.item,self.row,self.index)
        for k,v in (("id","alien"),("second",0),("record","broken")):
            with self.assertRaises(ValueError):
                score.verify_row(dict(self.item,**{k:v}),self.row,self.index)
        self.item["answers"]["adaptive"]="intrusion"
        with self.assertRaises(ValueError):
            score.verify_row(self.item,self.row,self.index)

    def test_groups_and_correction(self):
        diff = np.array([1.,1.,0.])
        deltas = {key:diff for key in [("small","full","retry","em"),
                                      ("small","adaptive","fixed","em"),
                                      ("small","full","hidden","em")]}
        out = score.paired(deltas,np.array([0,0,1]),draws=500)["small"]
        main = out["full-retry"]["em"]
        self.assertAlmostEqual(main["delta"],200/3)
        self.assertEqual(main["family"],4)
        self.assertEqual(main["simultaneous95"],[0.,100.])
        self.assertEqual(out["adaptive-fixed"]["em"]["family"],3)
        self.assertNotIn("family",out["full-hidden"]["em"])

    def test_all_questions(self):
        key = [dict(pair=[1,0],answer="цель",bridge="связь")]*2
        empty = dict(self.item,usable=False,second=None,answers={a:"" for a in p.ARMS},route={})
        self.item["answers"].update(full="цель",retry="связь")
        rows = [self.item,empty]
        f = score.arrays(rows,key)
        self.assertEqual(f["full"]["em"].mean(),.5)
        self.assertEqual(f["retry"]["bridge"].mean(),.5)
        d = score.describe(rows,key,f)
        self.assertEqual(d["subsets"]["pair"]["n"],1)
        self.assertEqual(d["subsets"]["other"]["n"],1)
        self.assertEqual(d["subsets"]["all"]["changes"]["full-retry"]["wins"],1)
        self.assertEqual(d["changed"],1)
