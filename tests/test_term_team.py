"""Synthetic interface checks. No quality measurement or model calls."""
import json
import re
import unittest
from unittest.mock import patch

from experiments import term_team as t
from experiments import team_score as scoring


class Fixture:
    def __init__(self, fail=False):
        self.raw = {}
        self.fail = fail

    def __call__(self, requests):
        out = {}
        for tag, (uid, q) in requests.items():
            ref = t.b.digest([uid, q])
            if ref not in self.raw:
                if '"tool"' in q["regex"]:
                    allowed = re.search(r"\[([KMC]+)\]", q["regex"])[1]
                    key = allowed[-1] if "K. Именные" in q["messages"][-1]["content"] else allowed[0]
                    result = {"tool": key}
                else:
                    result = {"tags": "1 B 2 I 3 O 4 O"}
                output = json.dumps(result, separators=(",", ":"))
                assert re.fullmatch(q["regex"], output)
                self.raw[ref] = dict(id=uid, **q, output=output, finish="length" if self.fail else "stop")
            out[tag] = ref, self.raw[ref]
        return out


class TeamTest(unittest.TestCase):
    def setUp(self):
        self.view = dict(id="fixture", tokens=["Разъём", "лампы", "светится", "."])
        self.cache = {"fixture": {"spans": [[0, 2], [1, 2]]}}
        self.forms = dict.fromkeys(self.view["tokens"], "NOUN")
        self.fixture = Fixture()
        fake = patch.object(t, "skills", return_value={k: (k, "skill_" + k) for k in t.ALL})
        fake.start()
        self.addCleanup(fake.stop)
        self.row, = t.execute([self.view], self.cache, self.forms, self.fixture)

    def msg(self, arm, n=-1, part=1):
        return self.fixture.raw[self.row["refs"][arm][n]]["messages"][part]["content"]

    def test_scoped(self):
        with self.assertRaises(ValueError):
            t.execute([dict(self.view, terms=[])], self.cache, self.forms, self.fixture)
        self.assertNotIn("Разметка A", self.msg("full", 1))
        self.assertEqual(self.row["refs"]["full"][:5], self.row["refs"]["no_revision"])
        self.assertNotIn("Разметка A", self.msg("no_memory"))
        self.assertIn("Заключение проверки", self.msg("no_memory"))
        self.assertNotIn("Заключение проверки", self.msg("no_critic"))
        self.assertIn("Разметка A", self.msg("no_critic"))
        self.assertNotIn("Ты лингвист", self.msg("no_roles", 1, 0))
        self.assertIn("skill_", self.msg("no_roles", 1, 0))
        for i in range(6):
            self.assertNotIn("skill_", self.msg("no_skills", i, 0))
            self.assertNotIn("Люменитовый", self.msg("no_examples", i, 0))

    def test_observe_then_choose(self):
        self.assertIn("K. Именные", self.msg("full", 3))
        self.assertNotIn("K. Именные", self.msg("open_loop", 3))
        self.assertIn("C. Все позиции", self.msg("full"))
        self.assertNotIn("C. Все позиции", self.msg("no_concordance"))
        self.assertIn("M. Части", self.msg("open_loop"))
        self.assertNotIn("K. Именные", self.msg("no_klan"))
        self.assertNotIn("M. Части", self.msg("no_tools"))
        self.assertEqual(len(self.row["trace"]["all_tools"]), 3)
        self.assertEqual(len({x["executed"] for x in self.row["trace"]["random_pair"]}), 2)

    def test_replay_and_failure(self):
        self.assertEqual(set(self.row["pred"]), set(t.ARMS))
        self.assertEqual(len(self.row["refs"]["serial6"]), 6)
        self.assertEqual(self.row["refs"]["serial6"][:1], self.row["refs"]["rich"])
        self.assertEqual(self.row, t.execute([self.view], self.cache, self.forms, self.fixture)[0])
        row, = t.execute([self.view], self.cache, self.forms, Fixture(True))
        self.assertEqual(set(row["failed"]), set(t.ARMS))
        self.assertEqual(row["pred"], {})
        self.fixture.raw[self.row["refs"]["full"][0]]["id"] = "wrong"
        with self.assertRaises(ValueError):
            t.execute([self.view], self.cache, self.forms, self.fixture)

    def test_paired_statistics(self):
        runs = {m: ([self.row], {}) for m in scoring.MODELS5}
        with patch.object(scoring, "N_BOOT", 100):
            result = scoring.evaluate(runs, [{"terms": [[0, 2]]}])
        self.assertEqual(result["primary_small_full_minus_serial6"]["delta"], 0)
        self.assertEqual(len(result["small_full_vs_large"]), 8)
        self.assertEqual(result["secondary_small_full_minus"]["no_critic"]["family"], 16)
        self.assertEqual(result["models"][scoring.LARGE]["full_minus"]["direct"]["family"], 85)


if __name__ == "__main__":
    unittest.main()
