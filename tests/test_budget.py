"""Budget and Router checks with in-memory responses and no model API calls."""

import json
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

from languageagent.budget import (
    BudgetExceeded,
    BudgetPlan,
    BudgetTracker,
    Limits,
    load_plan,
    pilot_feasibility,
)
from languageagent.optimize import ARMS, CONTROLS
from languageagent.router import Router


class BudgetTests(unittest.TestCase):
    def test_plan_json_allocates_each_arm_and_rejects_overbooking(self):
        arms = ("llm", "gepa", "ours")
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "plan.json"
            file.write_text(
                json.dumps(
                    {
                        "max_tokens": 5_000,
                        "search": {"calls": 4, "tokens": 1000, "usd": "0.02"},
                        "application": {"calls": 2, "tokens": 1000, "usd": "0.01"},
                    }
                )
            )
            plan = load_plan(file, arms, 14, 0.07)
            self.assertEqual(plan.as_dict()["arms"]["llm"]["search"]["calls"], 0)
            self.assertEqual(
                plan.as_dict()["arms"]["gepa"], plan.as_dict()["arms"]["ours"]
            )
            with self.assertRaisesRegex(ValueError, "above the run ceiling"):
                load_plan(file, arms, 13, 0.07)
            with self.assertRaisesRegex(ValueError, "above the run ceiling"):
                load_plan(file, arms, 14, 0.06)
            file.write_text('{"max_tokens": 100, "max_tokens": 200}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_plan(file, arms, 14, 0.07)

    def test_unit_limits_preflight_and_settlement(self):
        plan = BudgetPlan.uniform(
            ("gepa", "ours"),
            total=Limits(8, 6000, ".05"),
            search=Limits(3, 2000, ".02"),
            application=Limits(1, 1000, ".005"),
        )
        ledger = BudgetTracker(plan)
        with self.assertRaises(BudgetExceeded) as mismatch:
            ledger.begin("ours", "test", 1500, 500)
        self.assertEqual(mismatch.exception.as_dict()["dimension"], "tokens")
        self.assertEqual(ledger.total.calls, 0)
        ticket = ledger.begin("ours", "val", 500, 500)
        ledger.settle(
            ticket, {"prompt_tokens": 200, "completion_tokens": 30, "cost": ".001"}
        )
        self.assertEqual(ledger.snapshot()["total"]["reported"]["usd"], "0.001")
        other = ledger.begin("gepa", "train", 500, 500)
        with self.assertRaises(BudgetExceeded) as overshoot:
            ledger.settle(
                other, {"prompt_tokens": 2500, "completion_tokens": 30, "cost": ".002"}
            )
        self.assertEqual(overshoot.exception.moment, "after_usage")
        self.assertEqual(overshoot.exception.spent, 2530)
        self.assertEqual(
            ledger.snapshot()["arms"]["gepa"]["search"]["reported"]["prompt_tokens"],
            2500,
        )
        with self.assertRaisesRegex(ValueError, "already settled"):
            ledger.settle(
                other, {"prompt_tokens": 1, "completion_tokens": 0, "cost": 0}
            )

    def test_price_and_calls_distinct_from_tokens(self):
        plan = BudgetPlan.uniform(
            ("gepa",),
            total=Limits(2, 10_000, ".0002"),
            search=Limits(1, 5000, ".0001"),
            application=Limits(1, 5000, ".0001"),
        )
        ledger = BudgetTracker(plan)
        with self.assertRaises(BudgetExceeded) as usd:
            ledger.begin("gepa", "train", 1000, 1000)
        self.assertEqual(usd.exception.dimension, "usd")
        ledger.begin("gepa", "train", 1, 1)
        with self.assertRaises(BudgetExceeded) as calls:
            ledger.begin("gepa", "val", 1, 1)
        self.assertEqual(calls.exception.dimension, "calls")
        ledger.begin("gepa", "test", 1, 1)
        self.assertEqual(ledger.snapshot()["total"]["unconfirmed"]["calls"], 2)

    def test_pilot_lower_bounds_and_full_candidate_scenarios(self):
        seven = (*ARMS, *CONTROLS)
        for arms, strict, normal, all_accepted in (
            (seven, 120, 156, 204),
            ((*seven, "one_edit"), 133, 169, 217),
        ):
            plan = pilot_feasibility(
                arms,
                4,
                4,
                8,
                3,
                candidates_per_document=(0, 1),
                prompt_tokens=3000,
                completion_tokens=300,
            )
            self.assertEqual(plan["lower_bound"]["calls"], strict)
            self.assertEqual(plan["scenarios"][0]["calls"], normal)
            self.assertEqual(plan["scenarios"][1]["calls"], all_accepted)
            self.assertFalse(plan["scenarios"][0]["fits_call_limits"])
            self.assertEqual(plan["scenarios"][2]["verification_calls"], 68)
            self.assertEqual(plan["scenarios"][2]["calls"], normal + 68)
            self.assertEqual(
                plan["scenarios"][0]["assumed_total_tokens"], normal * 3300
            )
        plan = BudgetPlan.uniform(
            (*seven, "one_edit"),
            total=Limits(150, 580_000, ".25"),
            search=Limits(21, 84_000, ".03"),
            application=Limits(5, 20_000, ".0125"),
        )
        available = pilot_feasibility(plan.arms, 4, 2, 2, 1, plan, (1,))
        self.assertTrue(available["scenarios"][-1]["fits_call_limits"])
        self.assertIn(
            "ours:search:calls",
            pilot_feasibility(
                seven,
                4,
                2,
                2,
                1,
                BudgetPlan.uniform(
                    seven,
                    total=Limits(150, 580_000, ".25"),
                    search=Limits(10, 84_000, ".03"),
                    application=Limits(5, 20_000, ".0125"),
                ),
                (1,),
            )["scenarios"][-1]["call_limits_exceeded"],
        )


class RouterTests(unittest.TestCase):
    route: ClassVar[dict] = {
        "model": "test/model",
        "provider": "offline",
        "tag": "offline",
        "params": [],
    }
    messages: ClassVar[list] = [{"role": "user", "content": "Offline fixture."}]

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        mock_key = patch("languageagent.router.require_key")
        mock_key.start()
        self.addCleanup(mock_key.stop)
        self.plan = BudgetPlan.uniform(
            ("gepa",),
            total=Limits(5, 20_000, ".10"),
            search=Limits(3, 12_000, ".06"),
            application=Limits(2, 8000, ".04"),
        )

    def new_router(self, plan=None):
        return Router(self.route, self.folder, 42, 5, 0.10, budget=plan)

    def response(self, finish="stop"):
        return {
            "model": self.route["model"],
            "provider": self.route["provider"],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5, "cost": 0.001},
            "choices": [{"finish_reason": finish, "message": {"content": "fixture"}}],
        }

    @patch("languageagent.router.wire")
    def test_phase_barrier_and_fatal_error_are_sticky(self, wire):
        client = self.new_router(self.plan)
        with self.assertRaisesRegex(RuntimeError, "freeze_search") as before:
            client.call(self.messages, "gepa", "test", "closed-fixture")
        with self.assertRaises(RuntimeError) as frozen:
            client.freeze_search()
        self.assertIs(frozen.exception, before.exception)
        wire.assert_not_called()
        other = self.new_router(self.plan)
        other.freeze_search()
        with self.assertRaises(RuntimeError):
            other.call(self.messages, "gepa", "val", "public-fixture")
        wire.assert_not_called()

    @patch("languageagent.router.time.sleep")
    @patch("languageagent.router.wire")
    def test_429_counts_in_search_and_keeps_unconfirmed_usage(self, wire, sleep):
        wire.side_effect = [{"http_error": 429}, self.response(), self.response()]
        client = self.new_router(self.plan)
        client.call(self.messages, "gepa", "train", "public-fixture")
        client.freeze_search()
        client.call(self.messages, "gepa", "test", "closed-fixture")
        tracked = client.budget_snapshot()["arms"]["gepa"]
        self.assertEqual(tracked["search"]["charged"]["calls"], 2)
        self.assertEqual(tracked["search"]["unconfirmed"]["calls"], 1)
        self.assertEqual(tracked["application"]["charged"]["calls"], 1)
        self.assertEqual(client.calls, 3)
        attempts = [
            json.loads(line)
            for line in (self.folder / "budget_attempts.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            [(x["http_error"], x["usage_reported"]) for x in attempts],
            [(429, False), (None, True), (None, True)],
        )
        sleep.assert_called_once()

    @patch("languageagent.router.wire")
    def test_strict_length_is_incomplete_but_legacy_is_compatible(self, wire):
        wire.return_value = self.response("length")
        strict = self.new_router(self.plan)
        with self.assertRaisesRegex(RuntimeError, "Truncated"):
            strict.call(self.messages, "gepa", "train", "public-fixture")
        self.assertEqual(strict.budget_snapshot()["total"]["charged"]["calls"], 1)
        legacy = self.new_router()
        raw, _ = legacy.call(self.messages, "gepa", "test", "closed-fixture")
        self.assertEqual(raw, "fixture")
        self.assertIsNone(legacy.budget_snapshot())


if __name__ == "__main__":
    unittest.main()
