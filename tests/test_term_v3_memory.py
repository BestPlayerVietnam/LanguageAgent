"""Synthetic records only. No weights, credentials, labels from disk or device calls."""
from collections import Counter
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.term_v3 import launch, memory, run, score, study


class Fixture:
    def __init__(self, *, break_length=False, bad_inverse=False, bad_bit=False):
        self.batches = []
        self.break_length = break_length
        self.bad_inverse = bad_inverse
        self.bad_bit = bad_bit

    def __call__(self, uid, queries):
        self.batches.append(queries)
        records = {}
        for ref, query in queries.items():
            sys, msg = [t["content"] for t in query["messages"]]
            finish = "stop"
            prompt = len(sys + msg)
            if "grammar" in query:
                body = msg.split("Кандидаты\n")[1].split("\nПроверяется")[0]
                size = len(body.splitlines())
                pair = "две разметки" in sys
                label = "NN" if pair else "N"
                output = " ".join(f"{i+1} {label}" for i in range(size))
                if self.break_length and "0-0 2 2" in msg:
                    prompt += 1
                if self.bad_inverse and msg.endswith("специалиста N"):
                    finish = "length"
            elif "координатор" in sys:
                output = "1"
            else:
                output = "Y"
                if self.bad_bit:
                    finish = "length"
            raw = json.dumps(dict(out=output), separators=(",", ":"))
            if "regex" in query:
                assert re.fullmatch(query["regex"], raw)
            records[ref] = dict(query, id=uid, output=raw, finish=finish,
                                prompt_tokens=prompt, tokens=4, batch=0)
        return records


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.view, self.groups = run.synthetic()

    def test_vote_preservation(self):
        mem = memory.build(self.view["id"], self.groups)
        self.assertEqual(mem, memory.build(self.view["id"], self.groups))
        lines = {k: [line.split() for line in v.splitlines()] for k, v in mem.blocks.items()}
        self.assertEqual(lines["short"], [])
        self.assertEqual({len(mem.blocks[k]) for k in memory.LEVELS[1:]},
                         {len(mem.blocks["real"])})
        self.assertEqual(Counter(tuple(x[1:]) for x in lines["real"]),
                         Counter(tuple(x[1:]) for x in lines["shuffle"]))
        self.assertGreater(mem.changed, 0)
        for i, (address, a, b) in enumerate(lines["real"]):
            self.assertEqual(lines["mask"][i], [address, "2", "2"])
            self.assertEqual(lines["a"][i], [address, a, "2"])
            self.assertEqual(lines["b"][i], [address, "2", b])
            self.assertEqual(lines["shuffle"][i][0], address)

    def test_scope_keeps_all_rows_and_reveals_disjoint_votes(self):
        mem = memory.build(self.view["id"], self.groups)
        for group in self.groups:
            target = {(x.lo, x.hi) for x in group}
            entries = {k: v.splitlines() for k, v in mem.scoped(target).items()}
            for i, span in enumerate(mem.spans):
                inside = span in target
                self.assertEqual(entries["local"][i], entries["real" if inside else "mask"][i])
                self.assertEqual(entries["outside"][i], entries["mask" if inside else "real"][i])
        with self.assertRaises(ValueError):
            mem.scoped([(777, 999)])

    def test_barriers_and_isolation(self):
        fixture = Fixture()
        row = study.run_groups(self.view, self.groups, fixture)
        self.assertEqual(row["failed"], {})
        self.assertEqual(row["length_checks"], 16)
        self.assertEqual(len(row["pred"]), 66)
        self.assertEqual(len(fixture.batches), 3)
        before, editors, after = fixture.batches
        for q in list(before.values()) + list(after.values()):
            self.assertNotIn("Память", str(q))
        self.assertTrue(all("Память" in str(q) for q in editors.values()))
        self.assertEqual(len(after), 4)
        with self.assertRaises(ValueError):
            study.run_groups(dict(self.view, terms=[]), self.groups, Fixture())
        with self.assertRaises(ValueError):
            study.run_groups(self.view, self.groups, Fixture(break_length=True))

    def test_bad_counterfactual_does_not_destroy_factual(self):
        row = study.run_groups(self.view, self.groups, Fixture(bad_inverse=True))
        self.assertEqual(row["failed"], {})
        self.assertIn("error", row["groups"][0]["table"]["short/direct/NY"]["N"])
        row = study.run_groups(self.view, self.groups, Fixture(bad_bit=True))
        for a in row["pred"]:
            self.assertIn("/blind/", a)
        self.assertEqual(len(row["pred"]), 14)
        self.assertEqual(len(row["failed"]), 52)

    def test_audit_and_aggregate(self):
        for pool in run.SERIES:
            row = study.run_groups(self.view, self.groups, Fixture(), pool=pool)
            audited = {m: ([row], {}) for m in run.MODELS}
            docs = [dict(self.view, terms=[[0, 2]])]
            with patch.object(score, "bootstrap", return_value=np.ones((20, 1))):
                result = score.evaluate(audited, docs, pool)
            self.assertEqual(result["small"]["v3_over_consultation"]["delta"], 0)
            if pool == "pool":
                self.assertEqual(result["small"]["alignment"]["family"], len(score.MEMORY))
                self.assertEqual(result["small"]["payload"]["delta"], 0)
                self.assertEqual(result["small"]["local_x_outside"]["family"], 5)
            else:
                self.assertNotIn("payload", result["small"])
            json.dumps(result, allow_nan=False)

    def test_edits_do_not_count_format_errors_as_model_decisions(self):
        row = study.run_groups(self.view, self.groups, Fixture())
        for order in study.ORDERS:
            row["pred"]["mask/pre_linked/" + order] = [[1, 3]]
            row["pred"]["real/pre_linked/" + order] = [[0, 2], [5, 6]]
            row["pred"]["short/direct/" + order] = [[1, 3]]
        audited = {m: ([row], {}) for m in run.MODELS}
        gold = [{(0, 2)}]
        result = score.edit_report(audited, gold, np.ones((5, 1)), "pool")
        self.assertEqual(result["memory"]["helpful"]["delta"], 2)
        self.assertEqual(result["memory"]["harmful"]["delta"], 1)
        self.assertEqual(result["protocol"]["harmful"]["delta"], -1)
        del row["pred"]["mask/pre_linked/NY"]
        result = score.edit_report(audited, gold, np.ones((5, 1)), "pool")
        self.assertIn("unavailable", result["memory"])
        self.assertIn("harmful", result["protocol"])

    def test_gate_and_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with patch.object(launch.previous, "STATE", path / "state.json"), \
                    patch.object(run.v2, "SERIES", path):
                self.assertFalse(launch.ready())
                run.save(path / "state.json", dict(phase="complete"))
                run.save(path / "scores.json", dict(documents=79, models=dict.fromkeys(run.MODELS)))
                self.assertTrue(launch.ready())
        self.assertIn("--resume", launch.command(run.MODELS[0], [7], "pool", True))
        with self.assertRaises(ValueError):
            run.check_runtime(dict(graph="eager", draft_tokens=0, backend="xgrammar",
                                   compilation="0"), {"engine": {}})


if __name__ == "__main__":
    unittest.main()
