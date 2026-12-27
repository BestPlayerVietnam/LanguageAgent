from collections import Counter
import unittest
from experiments.active_reading.policy import choices,lexical,reader,read_all
from experiments.active_reading.data import prepare


class Tokens:
    def encode(self,s,**unused):
        return list(map(ord,s))

    def apply_chat_template(self,messages,**unused):
        return "\n".join(m["content"] for m in messages)


class Fixed:
    def request(self,name,qs):
        self.last = name
        digit = "1" if name=="first" else "0"
        if name=="pairs":
            self.count = len(qs)
        return [{"prompt":[2],"text":digit if q["regex"] else "ok","ids":[3],"finish":"stop"} for q in qs]

    def finish(self):
        assert self.last=="unlimited"


class TestReading(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="fixture",question="where",docs=[
            dict(title=f"book {i}",body="alpha beta gamma 7 delta") for i in range(10)])

    def test_equal_arms(self):
        s = choices(self.row,1,Tokens())
        for arm in s:
            self.assertNotIn("1",s[arm]["regex"])
        self.assertEqual(len(s["early"]["ids"]),len(s["delayed"]["ids"]))
        self.assertEqual(Counter(s["early"]["ids"]),Counter(s["shuffled"]["ids"]))
        self.assertNotEqual(s["early"]["ids"],s["shuffled"]["ids"])
        self.assertNotIn("alpha","".join(map(chr,s["delayed"]["ids"])))

    def test_pair_identity(self):
        self.assertEqual(lexical(self.row,1),7)
        self.assertEqual(reader(self.row,[1,7]),reader(self.row,[7,1]))
        f = Fixed()
        r = read_all([self.row],f,Tokens())
        self.assertEqual(f.count,2)
        self.assertEqual(len(r["predictions"][0]["answers"]),6)

    def test_no_labels(self):
        with self.assertRaises(ValueError):
            read_all([dict(self.row,answer="hidden")],Fixed(),Tokens())

    def test_order_and_answers(self):
        rows = [dict(id=str(i),type="comparison" if i<48 else "bridge",
                     context=dict(title=list("0123456789"),sentences=[["body"]]*10),
                     question="q",supporting_facts={"title":["5","4"]},answer="x") for i in range(192)]
        public,key = prepare(rows)
        changed = prepare([dict(r,answer="y",supporting_facts={"title":["2","1"]})
                           for r in reversed(rows)])
        self.assertEqual(changed[0],public)
        self.assertNotEqual(changed[1],key)
