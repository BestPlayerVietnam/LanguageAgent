"""Synthetic tests of the executor, support transcript and fold isolation."""
import unittest
from experiments.term_v7_rewrite import (Panel, Edit, replay, validate, vocabulary,
                                         trace, freeze, Counts)
from experiments.term_v7_screen import split


class EditTest(unittest.TestCase):
    def setUp(self):
        self.p = Panel(((0,2),(0,1),(1,2)),tuple(map(frozenset,[
            ["src=K","bit=0"],["src=A","bit=1"],["src=A","bit=0"]])),frozenset({(0,2)}))
        self.w = Edit("write",("src=A",))
        self.d = Edit("drop",("bit=0",))
        self.batch = [((self.p,),{(0,1)})]

    def test_write_and_drop(self):
        self.assertEqual(replay((self.p,),(self.w,)),{(0,1),(1,2)})
        self.assertEqual(replay((self.p,),(self.w,self.d)),{(0,1)})
        self.assertEqual(replay((self.p,),(Edit("write",("bit=0",)),)),self.p.initial)
        self.assertEqual(replay((self.p,),(Edit("write",("bit=1","src=A")),)),{(0,1)})

    def test_controls_share_answers_but_only_one_sees_feedback(self):
        def run(reveal):
            def controller(tags,history):
                self.assertEqual(set(tags),vocabulary(self.batch))
                if history:
                    self.assertEqual(history,((self.w,Counts(1,1,0) if reveal else None),))
                return (self.w,self.d)[len(history)]
            return trace(self.batch,vocabulary(self.batch),controller,2,reveal=reveal)
        actual = run(True)
        self.assertEqual(actual,run(False))
        code,observations = actual
        self.assertEqual(observations,(Counts(0,1,1),Counts(1,1,0),Counts(1,0,0)))
        self.assertEqual(freeze(code,self.batch)[0],code)
        held = [((self.p,),{(0,2)})]
        self.assertEqual(freeze(code,held)[0],())
        self.assertEqual(freeze((Edit("pass"),),self.batch)[0],())

    def test_no_arbitrary_instructions_or_new_features(self):
        for action in (Edit("run",("src=K",)),Edit("drop",("doc=1",)),
                       Edit("write",()),Edit("pass",("src=A",))):
            with self.assertRaises(ValueError):
                validate(action,vocabulary(self.batch))

    def test_partitions_are_disjoint_at_block_level(self):
        ids = ("a","b","a","c","d","e","f","g","h","i","b")
        for held in set(ids):
            pieces = split(ids,held)
            self.assertEqual(sorted(sum(pieces,())),list(range(len(ids))))
            blocks = [{ids[i] for i in part} for part in pieces]
            self.assertEqual(blocks[-1],{held})
            self.assertTrue(all(blocks))
            self.assertEqual(sum(map(len,blocks)),len(set(ids)))
