"""Exact language equivalence, independent of weights and labels."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from test_term_v3 import language, catalogs
from test_term_v3_memory import Fixture
from experiments.term_v3 import branches as b, protocol as p, memory, run, study
from experiments.term_v3_bio import codec, launch, score, run as bio_run
from experiments.term_v3_bio.study import paired, KEYS


class TestEquivalent(unittest.TestCase):
    def test_exact_images(self):
        for spans in catalogs():
            for pivot in range(len(spans)):
                panel = b.Panel(spans, pivot)
                for mode in ("single", *b.MODES):
                    canonical = list(language(codec.source_grammar(panel, mode)))
                    native = list(language(codec.grammar(panel, mode)))
                    for order in b.ORDERS:
                        def to_pair(x):
                            if mode == "single":
                                return (p._single(panel, x),) * 2
                            pair = b.decode(panel, x, mode, order)
                            return pair["N"], pair["Y"]
                        observed = [codec.decode(panel, x, mode, order) for x in native]
                        self.assertCountEqual([to_pair(x) for x in canonical],
                                              [(t["N"], t["Y"]) for t in observed])

    def test_explicit_failures_and_offset(self):
        panel = b.Panel(((10, 12), (11, 13), (12, 14)), 0)
        for bad in ("11 I 12 O 13 O 14 O", "11 B 12 O 13 O 14 O",
                    "11 B 12 I 13 O", "11 O 12 O 13 O 15 O"):
            with self.assertRaises(ValueError):
                codec.decode(panel, bad, "single", "NY")
        disconnected = "11 BO 12 IO 13 BO 14 IO"
        codec.decode(panel, disconnected, "anchor", "NY")
        with self.assertRaises(ValueError):
            codec.decode(panel, disconnected, "linked", "NY")
        codec.decode(panel, "11 BO 12 IB 13 BI 14 IO", "linked", "NY")

    def test_format_only(self):
        view, groups = run.synthetic()
        panel = b.Panel(tuple((i.lo, i.hi) for i in groups[0]), 1)
        mem = memory.build(view["id"], groups)
        for (_, _, mode, _), q in study.variants(view, panel, mem):
            bio = codec.convert(q, panel, mode)
            self.assertEqual(q["messages"][1], bio["messages"][1])
            self.assertIn(memory.LEGEND, bio["messages"][0]["content"])
            with self.assertRaises(ValueError):
                codec.convert(dict(q, grammar="bad"), panel, mode)


class TestPairing(unittest.TestCase):
    def setUp(self):
        self.view, self.groups = run.synthetic()
        self.queries = []

    def make_source(self, **kw):
        raw = {}
        fixture = Fixture(**kw)

        def capture(uid, pending):
            entries = fixture(uid, pending)
            for idx, rec in enumerate(entries.values()):
                rec["prompt_tokens"] = len(rec["messages"][1]["content"])
                rec["batch"] = len(fixture.batches) + idx // run.v2.BATCH
            raw.update(entries)
            return entries
        parent = study.run_groups(self.view, self.groups, capture)
        return parent, raw

    def editor(self, uid, queries):
        out = {}
        for i, (ref, query) in enumerate(queries.items()):
            self.assertIn("grammar", query)
            self.assertNotIn("regex", query)
            self.assertEqual(ref, study.digest([uid, query]))
            self.queries.append(query)
            body = query["messages"][1]["content"]
            payload = next(language(query["grammar"]))
            out[ref] = dict(query, id=uid, tokens=1, batch=i//run.v2.BATCH, finish="stop",
                            output=json.dumps({"out":payload}, separators=(",",":")),
                            prompt_tokens=len(body))
        return out

    def test_only_new_editor_replies_used(self):
        prior, raw = self.make_source()
        for item in raw.values():
            if "grammar" in item:
                item["output"] = "unused prior editor response"
        row, rebuilt = paired(self.view, self.groups, prior, raw, self.editor)
        self.assertEqual(len(row["pred"]), 66)
        self.assertEqual(row["failed"], {})
        self.assertEqual(row["matched"], len(self.queries))
        self.assertEqual(len(raw), len(rebuilt))
        for a, c in zip(row["groups"], prior["groups"], strict=True):
            for key in ("plan", "pivot", "signals", "catalog"):
                self.assertEqual(a[key], c[key])
            self.assertEqual(set(a["table"]), set(KEYS))
            for key in KEYS:
                for bit in "NY":
                    left = raw[c["table"][key][bit]["ref"]]
                    right = rebuilt[a["table"][key][bit]["ref"]]
                    self.assertEqual(left["messages"][1], right["messages"][1])
                    self.assertEqual(left["prompt_tokens"], right["prompt_tokens"])
        self.assertEqual(row, paired(self.view, self.groups, prior, raw, self.editor)[0])

    def test_mismatch_and_failed_reply(self):
        prior, raw = self.make_source()
        def broken(uid, queries):
            items = self.editor(uid, queries)
            next(iter(items.values()))["prompt_tokens"] += 1
            return items
        with self.assertRaisesRegex(ValueError, "lengths"):
            paired(self.view, self.groups, prior, raw, broken)
        def truncated(uid, queries):
            items = self.editor(uid, queries)
            for item in items.values():
                if item["messages"][1]["content"].endswith("специалиста N"):
                    item["finish"] = "length"
            return items
        row, _ = paired(self.view, self.groups, prior, raw, truncated)
        self.assertEqual(row["failed"], {})
        self.assertIn("error", row["groups"][0]["table"]["short/direct/NY"]["N"])
        prior, raw = self.make_source(bad_bit=True)
        row, _ = paired(self.view, self.groups, prior, raw, self.editor)
        self.assertEqual(row["failed"], prior["failed"])
        self.assertEqual(len(row["failed"]), 52)

    def test_paired_statistics(self):
        prior, raw = self.make_source()
        row, _ = paired(self.view, self.groups, prior, raw, self.editor)
        bio = {m: ([row], {}) for m in run.MODELS}
        ids = {m: [prior] for m in run.MODELS}
        docs = [dict(self.view, terms=[[0,2]])]
        with patch.object(score.original, "bootstrap", return_value=np.ones((10,1))):
            first = score.original.evaluate(bio, docs, "pool")
            second = score.original.evaluate({m:(rows,{}) for m,rows in ids.items()},docs,"pool")
            saved = json.loads(json.dumps(second, allow_nan=False))
            result = score.contrast_report(bio, ids, docs, first, saved)
            saved["families"]["primary"].clear()
            with self.assertRaisesRegex(ValueError, "families"):
                score.contrast_report(bio, ids, docs, first, saved)
        self.assertEqual(len(result["small_by_arm"]),33)
        key = "v3_over_consultation"
        self.assertAlmostEqual(result["small_interactions"]["primary"][key]["delta"],
                               first["small"][key]["delta"] - second["small"][key]["delta"])
        diag = result["models"][run.MODELS[0]][key]
        self.assertEqual(diag["common_valid"], 1)
        self.assertAlmostEqual(diag["valid_delta"], diag["delta"])
        del row["pred"]["short/direct/YN"]
        self.assertEqual(score.common_valid(([row], [prior]), [frozenset({(0, 2)})],
                                            score.original.PRIMARY[key]), {"common_valid": 0})
        json.dumps(result, allow_nan=False)

    def test_compressed_ledgers_and_resume(self):
        # Simulate both phases using the production ledger. No model is loaded.
        fake = Fixture()
        def generate(ledger, uid, items):
            provider = self.editor if ledger.llm == "BIO" else fake
            block = provider(uid, dict(items))
            for rec in block.values():
                rec["prompt_tokens"] = len(rec["messages"][1]["content"])
                rec["batch"] = ledger.index
            run.save(ledger.path / f"{ledger.index:04d}.json.gz", block)
            ledger.records.update(block)
            ledger.index += 1
        with tempfile.TemporaryDirectory() as tmp, patch.object(run.v2.Ledger, "generate", generate):
            root = Path(tmp)
            name = run.MODELS[0]
            def prepare(*args):
                return [], {"pool": self.groups}
            with (patch.object(bio_run, "SERIES", root/"target"),
                  patch.object(bio_run, "PARENT", root/"source"),
                  patch.object(run.v2, "PARENT", root/"drafts"),
                  patch.object(study, "prepare", prepare)):
                run.save(root/"drafts"/name/"rows"/"000.json",
                         {"id":self.view["id"], "refs":{"full":[]}})
                run.run_one(root/"source"/name, name, 0, self.view, {}, "pool", "ID")
                first = bio_run.execute(name, 0, self.view, {}, "BIO")
                self.assertEqual(first[0]["failed"], {})
                self.assertEqual(len(first[0]["pred"]), 66)
                self.assertEqual(first, bio_run.execute(name, 0, self.view, {}))
                files = sorted((root/"target"/name/"raw"/"000").glob("*.json.gz"))
                self.assertGreater(len(files), 1)
                files[-1].unlink()
                with self.assertRaisesRegex(ValueError, "Missing raw reply"):
                    bio_run.execute(name, 0, self.view, {})
                self.assertEqual(first, bio_run.execute(name, 0, self.view, {}, "BIO"))

    def test_no_premature_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with patch.object(launch.run, "LOG", path), patch.object(launch.run, "PARENT", path):
                self.assertFalse(launch.ready())
                state = path / "p06-state.json"
                state.write_text(json.dumps({"phase":"worker_error"}))
                with self.assertRaises(RuntimeError):
                    launch.ready()
                state.write_text(json.dumps(dict(phase="complete", failed={}, running={},
                                                 pending=[], finished=list(run.MODELS))))
                scores = path / "scores.json"
                for n in (78, 79):
                    scores.write_text(json.dumps(dict(pool="pool", documents=n, models=list(run.MODELS))))
                    if n == 78:
                        with self.assertRaises(ValueError):
                            launch.ready()
                    else:
                        self.assertTrue(launch.ready())
