import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from languageagent.budget import load_plan, pilot_feasibility
from languageagent.optimize import ARMS
from languageagent.project import ROOT, command, experiment, settings
from languageagent.retrieval import ALLABEL, bm25, diverse_pool


class Deployment(unittest.TestCase):
    def config(self, text):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "local.toml"
            file.write_text(text, encoding="utf-8")
            return settings(file)

    def test_credential_config(self):
        for text in [
            '[route]\napi_key = "invalid"',
            '[route]\nkey_env = "not_a_secret_value"',
            '[limits]\ncalls="500"',
            '[tools]\narm="ours"',
        ]:
            with self.assertRaises(ValueError):
                self.config(text)

    def test_overrides(self):
        cfg = self.config(
            '[route]\nkey_env="CUSTOM_API_KEY"\n[tools]\nfrozen_run="runs/example"\narm="ours"\noffset=8'
        )
        _, args = experiment(cfg, "tools", "cli", "python", Path("runs"))
        self.assertIn("--frozen-run", args)
        self.assertIn("ours", args)
        self.assertNotIn("--paid", args)
        self.assertEqual(cfg["klan"]["morphology"], "pymorphy2")

    def test_terms_do_not_depend_on_legacy_limits(self):
        with patch("languageagent.project.load_plan", side_effect=AssertionError):
            cfg = settings(terms=True)
            for action in ("terms", "terms-pilot"):
                _, args = experiment(cfg, action, "cli", "python", Path("runs"))
                self.assertFalse(
                    {"--usd", "--max-calls", "--budget-plan"}.intersection(args)
                )

    def test_pilot_requires_consent(self):
        for name, paid in [("pilot", False), ("smoke", True), ("preflight", True)]:
            with self.assertRaises(ValueError):
                experiment(settings(), name, "cli", "python", Path("runs"), paid=paid)

    def test_credentials_not_inherited(self):
        with (
            patch.dict(
                os.environ,
                {"TEST_API_KEY": "unrelated", "OPENROUTER_API_KEY": "sensitive"},
            ),
            patch("languageagent.project.subprocess.run") as run,
        ):
            command("unittest", [])
            self.assertFalse(
                any(k.endswith("_API_KEY") for k in run.call_args.kwargs["env"])
            )
            command("languageagent", [], key="one-call")
            env = run.call_args.kwargs["env"]
            self.assertNotIn("TEST_API_KEY", env)
            self.assertEqual(env["OPENROUTER_API_KEY"], "one-call")
            self.assertNotIn("one-call", str(run.call_args.args))

    def test_two_component_profile_is_explicit_and_bounded(self):
        cfg = settings(ROOT / "configs/two-step.toml")
        limits = cfg["limits"]
        self.assertEqual(cfg["experiment"]["steps"], 2)
        self.assertEqual(limits["usd"], settings()["limits"]["usd"])
        self.assertEqual(settings()["limits"]["calls"], 150)
        plan = load_plan(limits["baseline"], ARMS, limits["calls"], limits["usd"])
        report = pilot_feasibility(
            ARMS, 2, 2, 2, 2, plan, [20], max_calls=limits["calls"], usd=limits["usd"]
        )
        self.assertTrue(all(row["fits_call_limits"] for row in report["scenarios"]))

    def test_presets(self):
        for file in ("lab", "news"):
            cfg = settings(ROOT / f"configs/{file}.toml")
            _, args = experiment(cfg, "tools", "cli", "python", Path("runs"))
            self.assertNotIn("--paid", args)
            if file == "lab":
                self.assertNotIn("examples", cfg["tools"]["menu"])

    def test_retrieval(self):
        docs = [
            {"id": str(i), "tokens": [word]}
            for i, word in enumerate(["Нейрон", "нейрон", "компилятор"])
        ]
        self.assertEqual(
            [d["id"] for d, _ in bm25(["НЕЙРОН"], docs[::-1])], ["0", "1", "2"]
        )
        with self.assertRaises(ValueError):
            diverse_pool(docs, 2)

    @unittest.skipUnless(ALLABEL.is_file(), "Initialize ALLabel module")
    def test_author_pool(self):
        docs = [{"id": str(i), "tokens": [str(i), "word"]} for i in range(9)]
        selected = diverse_pool(docs, 5)
        self.assertEqual(len({d["id"] for d in selected}), 5)
        self.assertEqual(selected, diverse_pool(docs, 5))
