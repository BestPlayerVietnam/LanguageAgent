"""Synthetic checks of decision attribution and pilot-only orchestration."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, call
from experiments import term_v6_pilot_only as stop
from experiments.term_v6_veto import inspect_choice, Graph, decode


class RejectionTest(unittest.TestCase):
    def reason(self, spans, logits, idx):
        g = Graph(spans)
        p = g.partition(logits)[1]
        chosen = decode.fractional(g,p,sum(p))
        return inspect_choice(g,logits,p,chosen,idx)

    def test_isolated_low_utility(self):
        item = self.reason([(0,1),(1,2)],[-4.,2.],0)
        self.assertEqual(item["overlaps"],[])
        self.assertEqual(item["reason"],"negative_utility")
        self.assertAlmostEqual(item["forced_gap"],-item["margin"])
        self.assertAlmostEqual(item["standalone"],item["p"])

    def test_actual_competition_and_tie(self):
        item = self.reason([(0,1),(0,2)],[1.,1.1],0)
        self.assertGreater(item["margin"],0.)
        self.assertGreater(item["forced_gap"],0.)
        self.assertEqual(item["reason"],"displaced")
        # Equal logits can yield marginals a single ulp apart across libm builds.
        # Test that round-off case separately from the solver's exact tie rule.
        cases = [self.reason([(0,1),(0,2)],[1.,1.],i) for i in (0,1)]
        self.assertCountEqual([c["reason"] for c in cases],["tie","selected"])
        self.assertAlmostEqual(cases[0]["p"],cases[1]["p"])
        g = Graph([(0,1),(0,2)])
        p = (1/3,1/3)  # empty set and both possible singletons have unit mass
        chosen = decode.fractional(g,p,sum(p))
        self.assertEqual(chosen,(1,))
        self.assertEqual(inspect_choice(g,[0.,0.],p,chosen,0)["reason"],"tie")

    def test_never_extend(self):
        for passed,broken in [(True,False),(False,False),(True,True)]:
            with self.subTest(passed=passed,broken=broken), tempfile.TemporaryDirectory() as td:
                path = Path(td)/"pilot"
                path.mkdir()
                (path/"bank.json").touch()
                (path/"scores.json").write_text("{}")
                sha = stop.b.sha(path/"scores.json")
                spec = dict(registration="verified")
                marks = []
                def mark(phase,**detail):
                    marks.append((phase,detail))
                with (patch.object(stop.b,"ROOT",Path(td)),patch.object(stop,"check",return_value=spec),
                      patch.object(stop.a,"compute",side_effect=[sha, "mismatch" if broken else sha]) as run,
                      patch.object(stop.a,"passed",return_value=passed)):
                    if broken:
                        with self.assertRaisesRegex(ValueError,"mismatch"):
                            stop.finish(spec,mark)
                        self.assertFalse((path/"audited.json").exists())
                    else:
                        stop.finish(spec,mark)
                        self.assertEqual(marks[-1][0],"pilot_only")
                        self.assertEqual(marks[-1][1]["quality_criterion"],passed)
                        self.assertEqual(stop.b.read(path/"audited.json")["passes"],2)
                    self.assertEqual(run.call_args_list,[call("pilot"),call("pilot")])
