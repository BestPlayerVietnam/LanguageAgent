"""Causal ordering on stand-ins. These fixtures never provide empirical scores."""
import unittest
from experiments.term_v7_challenge import tokenize, Corpus, Challenge
from experiments.term_v7_sense import Meaning, Critique, witnesses, paired


class SenseTest(unittest.TestCase):
    def setUp(self):
        self.words = ("x","y")
        self.short = (1,2)
        self.corpus = Corpus(map(tokenize,("x y","a y","y b","x y y")))
        self.tool = Challenge(self.corpus,self.words,[self.short,(0,2)])
        self.pair = witnesses(self.corpus,self.tool,self.words,self.short,42)

    def test_only_residual_slots_in_different_documents(self):
        self.assertEqual(len({w.index for w in self.pair}),2)
        for w in self.pair:
            self.assertNotEqual(w.index,0)
            self.assertEqual(w.context[slice(*w.span)],("y",))
            if w.index==3:
                self.assertEqual(w.span,(2,3))
        tiny = Corpus([("y","y")])
        self.assertFalse(witnesses(tiny,Challenge(tiny,self.words,[self.short,(0,2)]),
                                   self.words,self.short,42))

    def test_commit_before_reveal_and_share_identical_replays(self):
        log = []
        def check(h,w):
            log.append(w.index)
            return Critique("unknown","fixture")
        def revise(public,h,w,o):
            self.assertIs(w,self.pair[0])
            log.append(o)
            return h
        response = paired((),self.pair,lambda _:Meaning("a","b"),check,revise)
        self.assertEqual(log,[self.pair[0].index,None,Critique("unknown","fixture"),self.pair[1].index])
        self.assertEqual(response["delayed"],response["early"])

    def test_different_programs_share_the_second_context(self):
        result = paired((),self.pair,lambda _:Meaning("x","y"),
                        lambda h,w:Critique("different","fixture"),
                        lambda public,h,w,o:h if o is None else Meaning("y","z"))
        a,b = result["early"],result["delayed"]
        self.assertIs(a[0],b[0])
        self.assertIs(a[1].example,b[1].example)
        self.assertNotEqual(a[1].hypothesis,b[1].hypothesis)
        self.assertEqual(paired((),(),None,None,None),{})
        with self.assertRaises(ValueError):
            paired((),self.pair,lambda _:Meaning("",""),None,None)
