import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from languageagent import graph_experiment as cli
from languageagent.aflow import AFlowConfig
from languageagent.budget import GRAPH_ARMS, load_plan
from languageagent.corpus import digest, save

EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "budget.example.json"


class GraphExperiment(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        ids = ["a", "b", "c"]
        save(self.root / "train.json", [{"id": n, "re_ok": True} for n in ids])
        save(
            self.root / "manifest.json",
            {
                "splits": {
                    "train": {
                        "ids": ids,
                        "sha256": digest((self.root / "train.json").read_bytes()),
                    },
                    "val": {"ids": ["z"]},
                    "test": {"ids": ["y"]},
                }
            },
        )
        self.args = [
            "--data",
            str(self.root),
            "--budget-plan",
            str(EXAMPLE),
            "--task",
            "re",
        ]

    def test_default_preflight_is_offline_and_train_only(self):
        with (
            patch.object(cli.router, "wire", side_effect=AssertionError("network")),
            patch.object(cli.router, "require_key", side_effect=AssertionError("key")),
            redirect_stdout(io.StringIO()) as out,
        ):
            cli.main(self.args)
        row = json.loads(out.getvalue())
        self.assertEqual(
            (row["train"], row["validation"], row["application"]), (["a"], ["b"], ["c"])
        )
        self.assertFalse(row["test_loaded"])
        self.assertEqual([c["calls"] for c in row["scenarios"]], [12, 15, 21, 57])
        self.assertFalse(row["scenarios"][-1]["fits_call_limits"])

    def test_seed_has_no_verifier_and_repeats_multiply_both_subsets(self):
        plan = load_plan(EXAMPLE, GRAPH_ARMS, 150, 0.25)
        config = AFlowConfig(max_rounds=2, max_proposals=2, validation_repeats=3)
        row = cli.forecast(2, 3, 4, config, 5, plan)
        self.assertEqual(row["arms"]["aflow_fixed"]["search"], 47)
        self.assertEqual(row["arms"]["aflow_structural"]["search"], 197)
        self.assertEqual(row["arms"]["aflow_structural"]["application"], 24)
        self.assertFalse(row["fits_call_limits"])

    def test_calibration_envelope_is_explicit_and_preserves_run_caps(self):
        plan = load_plan(
            EXAMPLE.with_name("aflow-calibration.json"), GRAPH_ARMS, 150, 0.25
        )
        config = AFlowConfig(max_rounds=1, max_proposals=1, validation_repeats=1)
        self.assertEqual(sum(v.calls for v in plan.allocations().values()), 150)
        self.assertEqual(sum(v.tokens for v in plan.allocations().values()), 580000)
        self.assertEqual(
            sum(v.usd for v in plan.allocations().values()), plan.total.usd
        )
        for k in (1, 3, 15, 23, 24):
            row = cli.forecast(1, 1, 1, config, k, plan)
            self.assertEqual(row["calls"], 12 + 3 * k)
            self.assertEqual(row["fits_call_limits"], k <= 23)

    def test_route_and_budget_checked_before_provider(self):
        with (
            patch.object(cli.router, "require_key", side_effect=AssertionError("key")),
            redirect_stdout(io.StringIO()),
            patch("sys.stderr", new=io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                cli.main(["pilot", *self.args])
            with self.assertRaises(SystemExit):
                cli.main(
                    [
                        "pilot",
                        *self.args,
                        "--model",
                        "model",
                        "--provider",
                        "tag",
                        "--repeats",
                        "15",
                    ]
                )
            with self.assertRaises(ValueError):
                cli.main([*self.args, "--candidates", "-1"])
