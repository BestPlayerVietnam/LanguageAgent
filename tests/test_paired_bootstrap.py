"""Synthetic checks for paired bootstrap and completed-run validation."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from languageagent.paired_bootstrap import analyze_runs, paired_bootstrap
from languageagent.task import metrics


def row(uid, tp, fp, fn):
    return {"id": uid, "score": metrics(tp, fp, fn)}


class BootstrapTests(unittest.TestCase):
    def test_same_draw_with_replacement_and_pooled_micro_f1(self):
        left = [row("a", 1, 0, 0), row("b", 0, 0, 9)]
        right = [row("b", 5, 0, 4), row("a", 1, 0, 0)]
        with patch("languageagent.paired_bootstrap.Random") as random:
            random.return_value.randrange.side_effect = [0, 0, 1, 1, 0, 1, 1, 0]
            result = paired_bootstrap(left, right, replicates=4, seed=17)
        random.assert_called_once_with(17)
        self.assertEqual(random.return_value.randrange.call_count, 8)
        self.assertAlmostEqual(result["left_micro"]["f1"], 2 / 11)
        self.assertAlmostEqual(result["right_micro"]["f1"], 12 / 16)
        self.assertAlmostEqual(result["delta_micro_f1"], (2 / 11) - (12 / 16))
        self.assertEqual(result["percentile_interval"], [-10 / 14, 0.0])

    def test_undefined_replicates_are_distinguished_and_not_imputed(self):
        left = [row("a", 0, 0, 0), row("b", 0, 0, 0), row("c", 1, 0, 0)]
        right = [row("a", 0, 1, 0), row("b", 0, 0, 0), row("c", 0, 0, 1)]
        with patch("languageagent.paired_bootstrap.Random") as random:
            random.return_value.randrange.side_effect = [0, 0, 0, 1, 1, 1, 2, 2, 2]
            result = paired_bootstrap(left, right, replicates=3)
        self.assertEqual(
            result["undefined_replicates"],
            {
                "total": 2,
                "left_only": 1,
                "right_only": 0,
                "both": 1,
            },
        )
        self.assertEqual(result["defined_replicates"], 1)
        self.assertEqual(result["percentile_interval"], [1.0, 1.0])
        self.assertEqual(result["undefined_fraction"], 2 / 3)
        all_empty = paired_bootstrap(
            [row("x", 0, 0, 0)], [row("x", 0, 0, 0)], replicates=3
        )
        self.assertIsNone(all_empty["percentile_interval"])
        self.assertIsNone(all_empty["delta_micro_f1"])
        self.assertEqual(all_empty["undefined_replicates"]["both"], 3)

    def test_right_undefined_and_seed_are_reproducible(self):
        left = [row("a", 0, 1, 0), row("b", 1, 0, 0)]
        right = [row("a", 0, 0, 0), row("b", 0, 0, 1)]
        answer = paired_bootstrap(left, right, replicates=100, seed=6)
        self.assertGreater(answer["undefined_replicates"]["right_only"], 0)
        self.assertEqual(
            answer, paired_bootstrap(left[::-1], right[::-1], replicates=100, seed=6)
        )
        self.assertNotEqual(
            answer, paired_bootstrap(left, right, replicates=100, seed=7)
        )

    def test_paired_identifiers_and_gold_totals_are_required(self):
        left = [row("a", 1, 0, 0)]
        invalid = (
            (left + left, left),
            (left, [row("b", 1, 0, 0)]),
            (left, [row("a", 2, 0, 0)]),
            (left, [{"id": "a", "score": {"tp": True, "fn": 0, "fp": 0}}]),
            ([], []),
        )
        for a, b in invalid:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                paired_bootstrap(a, b)


class RunTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)

    @staticmethod
    def write(folder, name, value):
        (folder / name).write_text(
            json.dumps(value, ensure_ascii=False), encoding="utf-8"
        )

    @staticmethod
    def write_lines(folder, name, values):
        (folder / name).write_text(
            "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values),
            encoding="utf-8",
        )

    def prepare(
        self,
        name,
        *,
        seed=42,
        status="complete",
        source="test",
        fixture=False,
        pilot=False,
    ):
        folder = self.base / name
        folder.mkdir()
        model, tag, provider = "fixture/model", "fixture/route", "Fixture"
        plans = {
            "ours": {"instruction": "rule\u2028one", "verifier": "check"},
            "extract_only": {},
        }
        protocol = {
            "task": "ner",
            "seed": seed,
            "application_source": source,
            "pilot": pilot,
            "fixture": fixture,
            "arms": list(plans),
            "test_size": 2,
            "train": ["train"],
            "validation": ["val"],
            "provider": {"model": model, "tag": tag, "provider": provider},
            "protocol": "gepa-component-verification-v3",
            "steps": 2,
            "manifest": {
                "dataset": "synthetic",
                "splits": {
                    "train": {"ids": ["train"]},
                    "val": {"ids": ["val"]},
                    "test": {"ids": ["a", "b"]},
                },
            },
        }
        items = {
            "ours": [row("a", 1, 0, 0), row("b", 0, 0, 1)],
            "extract_only": [row("b", 1, 0, 0), row("a", 0, 1, 1)],
        }
        summary = {
            "status": status,
            "task": "ner",
            "seed": seed,
            "ids": ["a", "b"],
            "model": model,
            "tag": tag,
            "scores": {"ours": metrics(1, 0, 1), "extract_only": metrics(1, 1, 1)},
        }
        entries = [
            dict(
                doc,
                plan=plans[arm],
                arm=arm,
                phase="test",
                checks=[{}] if arm == "ours" else [],
            )
            for arm, docs in items.items()
            for doc in docs
        ]
        usage = [
            {
                "arm": doc["arm"],
                "uid": doc["id"],
                "phase": "test",
                "kind": kind,
                "model": model,
                "provider": provider,
                "finish": "stop",
            }
            for doc in entries
            for kind in (["extract", "verify"] if doc["checks"] else ["extract"])
        ]
        self.write(folder, "protocol.json", protocol)
        self.write(folder, "summary.json", summary)
        self.write(folder, "frozen.json", plans)
        self.write_lines(folder, "predictions.jsonl", entries)
        self.write_lines(folder, "usage.jsonl", usage)
        return folder

    def test_separate_search_runs_and_document_replicates(self):
        a, b = self.prepare("a"), self.prepare("b", seed=43)
        output = analyze_runs([a, b], "ours", "extract_only", replicates=10, seed=12)
        self.assertEqual(output["between_search_runs"]["distinct_search_seeds"], 2)
        self.assertEqual(output["between_search_runs"]["sample_standard_deviation"], 0)
        for result, seed in zip(output["runs"], [42, 43], strict=True):
            self.assertEqual((result["documents"], result["replicates"]), (2, 10))
            self.assertEqual(
                (result["search_seed"], result["bootstrap_seed"]), (seed, 12)
            )
            self.assertEqual(len(result["sha256"]), 5)
            self.assertAlmostEqual(result["delta_micro_f1"], 2 / 3 - 1 / 2)
        with self.assertRaisesRegex(ValueError, "directory"):
            analyze_runs([a, a], "ours", "extract_only", replicates=1)

    def test_cli_accepts_only_complete_synthetic_shape(self):
        folder = self.prepare("cli")
        args = [
            sys.executable,
            "-B",
            "-m",
            "languageagent.paired_bootstrap",
            str(folder),
            "--left",
            "ours",
            "--right",
            "extract_only",
            "--replicates",
            "4",
            "--seed",
            "3",
        ]
        run = subprocess.run(args, capture_output=True, text=True, check=True)
        summary = json.loads(run.stdout)
        self.assertEqual(summary["runs"][0]["bootstrap_seed"], 3)
        self.assertEqual(summary["runs"][0]["replicates"], 4)
        self.write(folder, "incomplete.json", {"error": "BudgetExceeded"})
        rejected = subprocess.run(args, capture_output=True, text=True, check=False)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("incomplete marker", rejected.stderr)
        self.assertFalse(rejected.stdout)

    def test_rejects_pilot_fixture_and_incomplete(self):
        malformed = [
            self.prepare("pilot", status="pilot_only", source="train"),
            self.prepare("train_only", source="train"),
            self.prepare("pilot_flag", pilot=True),
            self.prepare("fixture", fixture=True),
            self.prepare("fixture_status", status="fixture_only"),
            self.prepare("interrupted", status="incomplete"),
        ]
        for folder in malformed:
            with (
                self.subTest(folder=folder),
                self.assertRaisesRegex(ValueError, "explicitly"),
            ):
                analyze_runs([folder], "ours", "extract_only", replicates=1)
        marked = self.prepare("marked")
        self.write(marked, "incomplete.json", {"error": "BudgetExceeded"})
        with self.assertRaisesRegex(ValueError, "incomplete marker"):
            analyze_runs([marked], "ours", "extract_only", replicates=1)

    def test_run_completeness_and_all_declared_arms_are_checked(self):
        for name, journal, operation, expected in (
            ("missing", "predictions.jsonl", lambda rows: rows[:-1], "Incomplete"),
            ("dup", "predictions.jsonl", lambda rows: rows + rows[:1], "unique"),
            ("missing_use", "usage.jsonl", lambda rows: rows[:-1], "exactly once"),
            (
                "truncated",
                "usage.jsonl",
                lambda rows: [rows[0] | {"finish": "length"}],
                "truncated",
            ),
        ):
            folder = self.prepare(name)
            rows = [
                json.loads(line)
                for line in (folder / journal).read_text(encoding="utf-8").split("\n")
                if line
            ]
            self.write_lines(folder, journal, operation(rows))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, expected):
                analyze_runs([folder], "ours", "extract_only", replicates=1)
        leaked = self.prepare("leaked")
        protocol = json.loads((leaked / "protocol.json").read_text())
        protocol["validation"] = ["a"]
        self.write(leaked, "protocol.json", protocol)
        with self.assertRaisesRegex(ValueError, "conflict"):
            analyze_runs([leaked], "ours", "extract_only", replicates=1)


if __name__ == "__main__":
    unittest.main()
