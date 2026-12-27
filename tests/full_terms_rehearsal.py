"""Opt-in end-to-end protocol check. Never loads a corpus or contacts a model."""

from unittest import TestCase

import test_terms as fixtures

from languageagent import term_experiment as experiment
from languageagent.corpus import digest, read, save
from languageagent.evidence import fingerprint
from languageagent.term_audit import verify


class SyntheticCampaign(TestCase):
    def test_all_model_seed_cells(self):
        test = fixtures.TestTerms("test_calibration")
        self.addCleanup(test.doCleanups)
        test.setUp()
        test.prepare()

        test.cfg = read(fixtures.SETTINGS)
        for name, folder, n in [
            ("ruserrc", test.root, [79, 24, 24]),
            ("inscriptor", test.root / experiment.LAB, [24, 19, 15]),
        ]:
            m = read(folder / "manifest.json")
            for k, size in zip(("train", "val", "test"), n):
                file = folder / (k + ".json")
                original = read(file)[0]
                docs = [
                    {
                        **original,
                        "id": f"{name}-{k}-{i}",
                        "tokens": [f"{name}-{k}-{i}", "пример", "разметка"],
                    }
                    for i in range(size)
                ]
                save(file, docs)
                m["splits"][k] = {
                    "ids": [d["id"] for d in docs],
                    "sha256": digest(file.read_bytes()),
                }
            save(folder / "manifest.json", m)
            experiment.PARTITIONS[name] = fingerprint(
                {k: [v["ids"], v["sha256"]] for k, v in m["splits"].items()}
            )
        result = test.launch(paid=True)
        assert len(read(test.out / "frozen.json")["programs"]) == 30
        p = test.out / result["directory"]
        a = read(p / "ruserrc.json")
        assert (
            len(a["averages"]) == 45
            and len(a["primary"]) == 2
            and len(
                [
                    k
                    for k in a["effects"]
                    if ".vs." in k and k.endswith(".ours_minus_raw")
                ]
            )
            == 6
        )
        assert len(read(p / "inscriptor.json")["averages"]) == 25
        self.assertEqual(verify(test.out)["rescored_predictions"], 6660)
        teacher = read(p / "teacher/ruserrc.json")
        self.assertEqual(len(teacher["runs"]), 15)
        self.assertFalse(teacher["joint_family"])
        effects = read(p / "mutators.json")["effects"]
        self.assertEqual(len(effects), 30)
        self.assertTrue(all(len(e["deltas_by_seed"]) == 3 for e in effects.values()))
        assert len(a["joint_family"]) == 3
        assert all("bonferroni_interval" in a["effects"][x] for x in a["joint_family"])
        for path in test.out.rglob("*"):
            if path.is_file():
                t = path.read_text(encoding="utf8").lower()
                assert not any(
                    x in t
                    for x in [
                        '"cost"',
                        '"usd"',
                        "billing",
                        '"max_calls"',
                        '"max_tokens"',
                        '"budget"',
                        '"pricing"',
                    ]
                ), path

        test.wire.assert_called()
