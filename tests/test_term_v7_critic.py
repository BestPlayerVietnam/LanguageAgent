"""Synthetic fixtures only. No fixed output is reported as a model prediction."""
import unittest
from experiments.term_v7 import critic,score
from experiments.term_v7.inference import valid,gloss,critique
from experiments.term_v7.data import marked


class Tests(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(score.exact(0,0),1.)
        self.assertEqual(score.exact(5,0),1./32)
        self.assertEqual(score.exact(1,2),.875)

    def test_always_same_and_unknown_fail(self):
        blocks = [[("1","1"),("0","1")]]*20
        s = score.stats(blocks)
        self.assertEqual(s["ba"],.5)
        self.assertFalse(s["passes"])
        u = score.stats([[("1","2"),("0","invalid")]]*20)
        self.assertEqual(u["ba"],0.)
        self.assertEqual(u["other"],20)
        self.assertFalse(u["passes"])
        self.assertTrue(score.stats([[("1","1"),("0","0")]]*20)["passes"])

    def test_decisions_blind_and_length_failure(self):
        self.assertFalse(valid(critique("x","y"),dict(text="1",finish="length")))
        self.assertFalse(valid(gloss("x"),dict(text=" ",finish="stop")))
        self.assertEqual(marked("abc",1,2),"a⟦b⟧c")
        row = dict(first="word_A",second="other_B",id="ID_HIDDEN",lemma="LEMMA_HIDDEN")
        log = []
        class Tape:
            def request(self,name,qs):
                log.append((name,qs))
                return [dict(text="gloss_C" if name=="definition" else "0",
                             finish="stop",prompt=[9],ids=[2]) for _ in qs]
            def finish(self):
                pass
        critic.evaluate([row,dict(row,second="new_D",id="XX")],Tape())
        self.assertEqual(len(log[0][1]),1)
        self.assertNotIn("other_B",str(log[0]))
        self.assertNotIn("new_D",str(log[0]))
        self.assertNotIn("word_A",str(log[1]))
        self.assertNotIn("HIDDEN",str(log))
        self.assertIn("gloss_C",str(log[1]))
        self.assertNotIn("gloss_C",str(log[2]))
