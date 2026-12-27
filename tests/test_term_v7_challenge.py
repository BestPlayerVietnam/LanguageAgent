"""Synthetic, free of benchmark content."""
import unittest
from experiments.term_v7_challenge import tokenize, Corpus, Challenge, Claim, dialogue
from experiments.term_v7_static import describe
from experiments.term_v7_identifiability import audit


class ChallengeTest(unittest.TestCase):
    def setUp(self):
        corpus = Corpus(map(tokenize,("X y z", "x y", "y z", "y", "x y z")))
        self.short = (1,2)
        self.left = (0,2)
        self.right = (1,3)
        self.tool = Challenge(corpus,("x","Y","z"),[self.short,self.left,self.right])

    def test_union_without_double_counting(self):
        part = self.tool.test(Claim(self.short,(self.left,)))
        self.assertEqual((part.occurrences,part.covered,part.residual),(5,3,2))
        self.assertEqual(part.remaining,((self.right,1),))
        all_ = self.tool.test(Claim(self.short,(self.left,self.right)))
        self.assertEqual((all_.covered,all_.residual,all_.residual_documents),(4,1,1))
        self.assertIn(("contrast","inner",True,True),describe(self.tool)[self.short])

    def test_partial_overlap_unknown_until_union_is_observed(self):
        counts = audit(self.tool)
        self.assertEqual(counts["unknown"],1)
        self.assertEqual(counts["partial"],1)
        corpus = Corpus(map(tokenize,("x y z","x y","y z","y")))
        complete = Challenge(corpus,("x","y","z"),[*self.tool.spans,(0,3)])
        self.assertEqual(audit(complete)["unknown"],0)

    def test_no_evidence_is_not_confirmation(self):
        tool = Challenge(Corpus([]),("x","y"),[self.left,self.short])
        e = tool.test(Claim(self.short,(self.left,)))
        self.assertEqual((e.occurrences,e.covered,e.residual),(0,0,0))
        self.assertIn(("contrast","outer",False,False),describe(tool)[self.left])

    def test_slot_offsets_and_validation(self):
        tool = Challenge(Corpus([tokenize("x-x y y")]),("x-x","y"),[self.left,self.short])
        e = tool.test(Claim(self.short,(self.left,)))
        self.assertEqual((e.occurrences,e.covered,e.residual),(2,1,1))
        for bad in ((),(self.short,),(self.left,self.left),((1,10),)):
            with self.assertRaises(ValueError):
                tool.test(Claim(self.short,bad))

    def test_blind_replay_gives_matching_final_observations(self):
        def run(immediate):
            def plan(menu,hist):
                self.assertEqual(menu,((self.short,(self.left,self.right)),))
                if hist:
                    self.assertEqual(hist[0][1] is not None,immediate)
                return Claim(self.short,(self.right if hist else self.left,))
            return dialogue(self.tool,plan,immediate=immediate)
        self.assertEqual(run(True),run(False))
        empty = Challenge(Corpus([]),("x",),[(0,1)])
        self.assertEqual(dialogue(empty,None,immediate=True),())
