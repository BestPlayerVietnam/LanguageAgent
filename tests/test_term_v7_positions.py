"""Synthetic tokenizer positions. No synthetic scores are used."""
from dataclasses import replace
import unittest
from experiments.term_v7.intervention import Fields,Case
from experiments.term_v7.preflight import inspect


class Tokens:
    def encode(self,x,add_special_tokens=False):
        return list(map(ord,x))
    def apply_chat_template(self,messages,**kwargs):
        return "\n".join(q["content"] for q in messages)


class Positions(unittest.TestCase):
    def setUp(self):
        self.x=Case(0,(0,1),"alpha","beta","gamma",(4,3))
        self.f=Fields(Tokens())

    def test_equal_layout(self):
        self.assertTrue(all(inspect(self.x,self.f)))
        a=self.f.judge(self.x,"early","old","0","new","1")
        b=self.f.judge(self.x,"delayed","old","0","new","1")
        self.assertEqual(a,b)

    def test_no_second_witness_while_revising(self):
        for arm in ("fresh","reread","delayed","early"):
            self.assertEqual(self.f.revise(self.x,"old","0",arm),
                    self.f.revise(replace(self.x,witness2="other"),"old","0",arm))
        with self.assertRaises(ValueError):
            self.f.revise(self.x,"X"*97,"0","early")

    def test_hidden_verdict(self):
        a=self.f.judge(self.x,"early_hidden","old","0","new","1")
        b=self.f.judge(self.x,"delayed_hidden","old","1","new","0")
        self.assertEqual(a,b)
