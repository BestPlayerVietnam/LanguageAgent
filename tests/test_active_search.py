from collections import Counter
import unittest
from experiments.active_reading.russian_data import prepare
from experiments.active_reading.search import Index,perform,plans
from experiments.active_reading.score import metrics


class Tokens:
    def encode(self,text,**kw):
        return list(map(ord,text))

    def apply_chat_template(self,items,**kw):
        return str(items)


class Sim:
    def request(self,name,qs):
        self.last = name
        if name=="pairs":
            self.count = len(qs)
        return [{"prompt":[2],"text":"бета","ids":[3],
                 "finish":"length" if name=="blind" else "stop"} for q in qs]

    def finish(self):
        assert self.last=="pairs"


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.pool = ["альфа река начало","бета горы","гамма реки"]
        self.forms = {"реки":["река"],"горы":["гора","горе"]}
        self.q = dict(id="fixture",question="альфа")

    def test_action(self):
        x = Index(self.pool,self.forms)
        self.assertEqual(x.search("альфа"),0)
        self.assertEqual(x.search("река",0),2)
        self.assertEqual(x.search("горе",0),1)
        self.assertEqual(x.search("слово",0),1)

    def test_mask(self):
        actions = plans(self.q,self.pool[0],Tokens())
        self.assertEqual(Counter(actions["early"]["ids"]),Counter(actions["shuffled"]["ids"]))
        self.assertEqual(len(actions["early"]["ids"]),len(actions["delayed"]["ids"]))

    def test_read(self):
        f = Sim()
        result = perform(dict(questions=[self.q],pool=self.pool,forms=self.forms,version=[]),f,Tokens())
        x, = result["predictions"]
        self.assertEqual(x["actions"]["early"],1)
        self.assertEqual(x["answers"]["blind"],"")
        self.assertIsNone(x["actions"]["blind"])
        self.assertEqual(f.count,len(set(x["actions"].values())-{None}))

    def test_key_independence(self):
        records = [dict(meta=dict(id=1),outputs="скрыто",inputs=dict(
            question="альфа",support_text="начало",text="конец"))]
        v,k = prepare(records,1)
        r = records[0]
        r["inputs"]["text"],r["inputs"]["support_text"] = "начало","конец"
        r["outputs"]="другой"
        v2,k2 = prepare(records,1)
        self.assertEqual(v2,v)
        self.assertNotEqual(k,k2)

    def test_hotpot(self):
        self.assertEqual(metrics(" The MOUNTAIN.","mountain"),(1,1))
        self.assertEqual(metrics("yes","yes indeed"),(0,0))
        self.assertEqual(metrics("",""),(0,0))
        self.assertEqual(metrics("two red cats","red cats cats"),(0,2/3))
