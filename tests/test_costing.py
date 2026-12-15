import unittest

from languageagent.budget import pilot_feasibility
from languageagent.costing import (
    ARMS_WITH_EDIT,
    PROTOCOLS,
    Footprint,
    _route_prices,
    cost_graph_pilot,
    measure_train,
    project,
)


def fixture_profile():
    footprint = Footprint(3, 100, 20, 150)
    names = (
        "extract",
        "extract_ouro",
        "verify",
        "reflect_plain",
        "reflect_verified",
        "reflect_verifier",
        "reflect_one_edit",
    )
    return {
        "candidates_per_document": 1.5,
        "footprints": dict.fromkeys(names, footprint),
    }


class CostingTests(unittest.TestCase):
    def test_every_fixed_scenario_matches_budget_by_arm_and_phase(self):
        for protocol in PROTOCOLS:
            _, train, val, test, steps, repeats = protocol
            authoritative = pilot_feasibility(
                ARMS_WITH_EDIT,
                train,
                val,
                test,
                steps,
                candidates_per_document=(0, 1, 5),
            )
            for scenario in authoritative["scenarios"]:
                result = project(
                    fixture_profile(),
                    protocol,
                    candidates=scenario["candidates_per_verified_document"],
                    accepted=scenario["accepted_proposals_per_gepa"],
                )
                self.assertEqual(result["calls"], repeats * scenario["calls"])
                self.assertEqual(result["input_tokens"], 100 * result["calls"])
                self.assertEqual(result["output_tokens"], 20 * result["calls"])
                self.assertEqual(set(result["per_arm"]), set(ARMS_WITH_EDIT))
                for arm, stages in scenario["arm_stage_calls"].items():
                    for stage, calls in stages.items():
                        self.assertEqual(
                            result["per_arm"][arm][stage]["calls"], repeats * calls
                        )

    def test_reflection_caps_and_decimal_route_pricing(self):
        result = project(
            fixture_profile(), PROTOCOLS[0], candidates=1, accepted=3, completion="cap"
        )
        reflective = sum(
            row["calls"]
            for name, row in result["by_kind"].items()
            if name.startswith("reflect")
        )
        self.assertEqual(reflective, 13)
        self.assertEqual(
            result["output_tokens"],
            reflective * 512 + (result["calls"] - reflective) * 768,
        )
        rates = [
            {
                "model": "fixture",
                "input_usd_per_million": "0.10",
                "output_usd_per_million": "0.20",
            }
        ]
        self.assertEqual(
            _route_prices({"input_tokens": 100_000, "output_tokens": 50_000}, rates)[0][
                "usd"
            ],
            "0.020000",
        )

    def test_gold_scenario_preserves_fractional_mean_and_repeat_scaling(self):
        once = project(fixture_profile(), PROTOCOLS[0], candidates=None, accepted=0)
        triple = project(fixture_profile(), PROTOCOLS[1], candidates=None, accepted=0)
        self.assertEqual(once["candidate_source"], "train_gold")
        self.assertEqual(once["candidates_per_document"], 1.5)
        self.assertEqual(once["by_kind"]["verify"]["calls"], 1.5 * (2 * 22 + 3 * 8))
        self.assertEqual(triple["calls"], once["calls"] * 3)
        self.assertEqual(triple["input_tokens"], once["input_tokens"] * 3)
        self.assertEqual(triple["output_tokens"], once["output_tokens"] * 3)

    def test_train_measurement_uses_real_templates_and_filters_ineligible_re(self):
        data = [
            {
                "id": "train-1",
                "tokens": ["метод", "поиска", "находит", "ответ"],
                "terms": [[0, 2], [3, 4]],
                "relations": [[0, 3, "USAGE"]],
                "re_ok": True,
            },
            {
                "id": "train-2",
                "tokens": ["анализ"],
                "terms": [[0, 1]],
                "relations": [],
                "re_ok": False,
            },
        ]
        for task, sizes in (("ner", (2, 3)), ("re", (1, 1))):
            profile = measure_train(data, task, len, one_edit_train=4, ouro_overhead=8)
            self.assertEqual((profile["documents"], profile["candidates_total"]), sizes)
            sizes = profile["footprints"]
            self.assertEqual(sizes["verify"].calls, profile["candidates_total"])
            self.assertAlmostEqual(
                sizes["extract_ouro"].mean_input - sizes["extract"].mean_input, 8
            )
            self.assertGreater(
                sizes["reflect_verified"].mean_input, sizes["reflect_plain"].mean_input
            )
            self.assertGreater(
                sizes["reflect_one_edit"].mean_input, sizes["reflect_plain"].mean_input
            )

    def test_graph_pilot_counts_train_queries_and_excludes_intermediate_texts(self):
        documents = [
            {
                "id": str(i),
                "tokens": ["нейронная", "сеть", "граф"],
                "terms": [[0, 2], [2, 3]],
                "relations": [[0, 2, "USAGE"]],
                "re_ok": True,
            }
            for i in range(4)
        ]
        for task, k in (("ner", 2), ("re", 1)):
            result = cost_graph_pilot(documents, task, len, [])
            self.assertEqual(result["calls"], 12 + 3 * k)
            self.assertEqual(
                result["calls_by_kind"], {"extract": 10, "graph": 2, "verify": 3 * k}
            )
            self.assertNotIn("нейронная", str(result))
            self.assertGreater(result["input_tokens"], 0)
        with self.assertRaises(ValueError):
            cost_graph_pilot(documents[:2], "ner", len, [])
