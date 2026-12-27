from unittest import TestCase
import numpy as np
from experiments.active_reading.score_search import component_ids,intervals,evaluate,measure
from experiments.active_reading.search import ARMS
from experiments.active_reading.audit import verify_match
from experiments.active_reading.explain import decompose,paired_rows
from experiments.active_reading.extraction import contains,count


class Metrics(TestCase):
    def test_slot(self):
        self.assertEqual(verify_match([1,2,3,4],[1,8,8,4],[1,3,2,4],[1,4]),2)
        with self.assertRaises(ValueError):
            verify_match([1,2,3,4],[1,8,8,4],[1,3,2,4],[1,5])

    def test_decompose(self):
        rows = [dict(id="a",first=3,actions=dict(delayed=2,early=5),
                     answers=dict(delayed="без",early="ледник"))]
        key = {"a":dict(pair=[5,3],answer="ледник")}
        record = paired_rows(rows,key,evaluate,"delayed",None)
        self.assertEqual(decompose(record)["pair_gained"]["net"],1)
        rows[0]["actions"]["delayed"]=5
        with self.assertRaises(ValueError):
            paired_rows(rows,key,evaluate,"delayed",None)

    def test_literal_answers(self):
        self.assertTrue(contains("Южная река, приток", "Река приток"))
        self.assertFalse(contains("Южная река", "Южная рек"))
        row = dict(id="x",first=0,actions={"early":1},answers={"early":"река"})
        key = {"x":dict(pair=[1,0],answer="озеро")}
        x = count([row],"early",["река","озеро"],key,{"x":"Река"})
        self.assertEqual((x["reference_pair_bridge"],x["available_correct"]),(1,0))

    def test_components(self):
        x = component_ids([(1,2),(4,5),(9,2),(8,7),(9,7)])
        self.assertEqual(len(set(x)),2)
        self.assertEqual(x[0],x[3])
        self.assertNotEqual(x[0],x[1])

    def test_weighting(self):
        out = intervals({"v":[1,1,1,0]},np.array([0,0,0,1]))
        self.assertEqual(out["v"],[75,0,100])

    def test_em(self):
        self.assertEqual(evaluate("«Озеро»!","озеро"),(1,1))
        self.assertEqual(evaluate("реки","река"),(0,0))
        self.assertEqual(evaluate("объект объект","объект"),(0,2/3))
        self.assertEqual(evaluate("",""),(0,0))

    def test_no_first_exclusion(self):
        rows = [dict(first=i,actions={a:5 if a=="early" else None for a in ARMS},
                     answers={a:"ледник" if a=="early" else "" for a in ARMS}) for i in [3,0]]
        values,diag = measure(rows,[dict(answer="ледник",pair=[5,3])]*2)
        self.assertEqual(diag["delayed"]["em"],[2,0])
        self.assertEqual(diag["delayed"]["pair"],[1,0])
        self.assertEqual(values["early"]["pair"].mean(),.5)
        self.assertEqual(values["early"]["em"].mean(),1.)
