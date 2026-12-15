import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lexicon import LexiconError
from lexicon.dialing import DialingModel, publish_dialing

ROOT = Path(__file__).resolve().parents[2]
DATA = os.environ.get("KLAN_DIALING_DATA")
CLI = os.environ.get("KLAN_LEXICON_TEST_CLI")


class NativeDialingModel(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "draft"
        self.source.mkdir()
        (self.source / "rgramtab.tab").write_bytes("аа A С мр,ед,им\r\nаб A С мр,ед,рд\r\n".encode("cp1251"))
        (self.source / "rmorphs.mrd").write_bytes(
            "1\r\n%*аа%А*аб\r\n0\r\n0\r\n0\r\n1\r\nСАД 0 0 0 - -\r\n".encode("cp1251")
        )
        self.destination = self.root / "result"
        self.original = {file.name: file.read_bytes() for file in self.source.iterdir()}

    def tearDown(self):
        self.assertEqual({file.name: file.read_bytes() for file in self.source.iterdir()}, self.original)

    def test_inspection_and_native_metadata_preservation(self):
        model = DialingModel(self.source)
        old = model.inspect(0, "САД")
        self.assertEqual(old["template_lemmas"], [0])
        self.assertEqual([row["surface"] for row in old["forms"]], ["САД", "САДА"])
        self.assertEqual(old["forms"][1]["tags"], ["мр", "ед", "рд"])
        report = publish_dialing(self.source, {
            "paradigms": [{"index": 1, "forms": [{"suffix": "А", "ancode": "аа"}]}],
            "lemmas": [{"stem": "НОВ", "paradigm": 1, "template_lemma": 0}],
        }, self.destination)
        self.assertEqual(report["new_lemmas"][0]["normal_form"], "НОВА")
        result = DialingModel(self.destination)
        self.assertEqual(result.paradigms[0], model.paradigms[0])
        self.assertEqual(result.blocks[1:4], model.blocks[1:4])
        self.assertEqual(result.lemmas[0], model.lemmas[0])
        self.assertEqual(result.lemmas[1].decode("cp1251"), "НОВ 1 0 0 - -\r\n")
        self.assertEqual(result.grammar_data, model.grammar_data)

    def test_invalid_patch_cannot_publish_partial_output(self):
        cases = [
            {"lemmas": [{"stem": "САД", "paradigm": 0, "template_lemma": 0}]},
            {"lemmas": [{"stem": "НОВ", "paradigm": 3, "template_lemma": 0}]},
            {"lemmas": [{"stem": "НОВ", "paradigm": 0, "template_lemma": 1}]},
            {"lemmas": [], "paradigms": [{"index": 1, "forms": [{"suffix": "", "ancode": "уу"}]}]},
            {"lemmas": [], "paradigms": [{"index": 0, "forms": [{"suffix": "", "ancode": "аа"}]}]},
        ]
        for edits in cases:
            with self.subTest(edits=edits), self.assertRaises(LexiconError):
                publish_dialing(self.source, edits, self.destination)
            self.assertFalse(self.destination.exists())

    def test_disk_failure_does_not_publish(self):
        edits = {"lemmas": [{"stem": "НОВ", "paradigm": 0, "template_lemma": 0}]}
        with patch("lexicon.dialing.os.fsync", side_effect=OSError("fixture write failure")):
            with self.assertRaises(OSError):
                publish_dialing(self.source, edits, self.destination)
        self.assertFalse(self.destination.exists())

    @unittest.skipUnless(CLI and DATA, "set KLAN_LEXICON_TEST_CLI and KLAN_DIALING_DATA")
    def test_real_mrd_roundtrip_via_unchanged_cpp_lexer(self):
        real_copy = self.root / "stock"
        real_copy.mkdir()
        for file in ("rgramtab.tab", "rmorphs.mrd"):
            shutil.copyfile(Path(DATA) / file, real_copy / file)
        base_model = DialingModel(real_copy)
        template = base_model.inspect(88, "КНИГ")["template_lemmas"][0]
        edits = {
            "paradigms": [{"index": len(base_model.paradigms), "forms": [
                {"suffix": "", "ancode": "аа"}, {"suffix": "А", "ancode": "аб"},
            ]}],
            "lemmas": [
                {"stem": "КЛАНМОРФКНИГ", "paradigm": 88, "template_lemma": template},
                {"stem": "КЛАНТЕСТСЛОВ", "paradigm": len(base_model.paradigms), "template_lemma": template},
            ],
        }
        completed = subprocess.run(
            [sys.executable, "-B", "-m", "lexicon", "dialing-edit", str(real_copy), "-", str(self.destination)],
            input=json.dumps(edits).encode("utf-8"), cwd=ROOT, capture_output=True, check=True, timeout=20,
        )
        self.assertEqual(len(json.loads(completed.stdout)["new_lemmas"]), 2)
        def analyze(dictionary):
            native = subprocess.run(
                [CLI, "analyze", "--dictionary", str(dictionary), "--mode", "morphological"],
                input="кланморфкниги клантестслова книги".encode(), cwd=ROOT,
                capture_output=True, check=True, timeout=35,
            )
            result = json.loads(native.stdout)
            self.assertEqual(result["lemmatizer"], "dialing")
            return {m["surface"]: m["variants"] for m in result["mentions"]}
        old, edited = analyze(real_copy), analyze(self.destination)
        self.assertEqual(old["книги"], edited["книги"])
        self.assertFalse(old["клантестслова"][0]["gram_tags"])
        for surface, norm, tag in (
            ("кланморфкниги", "КЛАНМОРФКНИГА", "мн"),
            ("клантестслова", "КЛАНТЕСТСЛОВ", "рд"),
        ):
            self.assertTrue(any(row["norm"] == norm and tag in row["gram_tags"] for row in edited[surface]), edited[surface])


if __name__ == "__main__":
    unittest.main()
