import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lexicon import LexiconError
from lexicon.phrases import edit_snapshot, list_phrases

ROOT = Path(__file__).resolve().parents[2]
EXE = os.environ.get("KLAN_LEXICON_TEST_CLI")
DIALING_DATA = os.environ.get("KLAN_DIALING_DATA")


class PhraseEditorTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.prefix = self.source / "словарь.v1"
        strings = {
            "words": "НЕЙРОННЫЙ|4|0|0|0|0|0|\nСЕТЬ|1|0|0|0|0|0|\nАНАЛИЗ|1\n",
            "phrases": "\r\nАНАЛИЗ СЕТИ|0|старое|АНАЛИЗ,СЕТЬ\r\n"
                       "СЕТЬ|1|статистика|СЕТЬ|1|4|2|7:4:2\r\n"
                       "ОБЗОР|0|\r\nУЗЕЛ|0|типизация|СЕТЬ|1",
            "themes": "7|Тема|0|0\n",
            "syn": "",
        }
        for suffix, text in strings.items():
            self.prefix.with_suffix("." + suffix).write_bytes(text.encode("utf-8"))
        (self.source / "словарь_stop.words").write_bytes(b"noise|0\r\n")
        self.original = {item.name: item.read_bytes() for item in self.source.iterdir()}
        self.destination = self.root / "результат"

    def tearDown(self):
        self.assertEqual({item.name: item.read_bytes() for item in self.source.iterdir()}, self.original)

    @staticmethod
    def addition():
        return {"op": "add", "phrase": {"norm": "НЕЙРОННЫЙ СЕТЬ", "rule": "проверено",
                "components": [{"norm": "НЕЙРОННЫЙ", "type": 4}, {"norm": "СЕТЬ", "type": 1}]}}

    def run_cli(self, *args, input=None):
        return subprocess.run([sys.executable, "-B", "-m", "lexicon", *map(str, args)],
                              cwd=ROOT, input=input, capture_output=True, check=False)

    def test_list_legacy_and_typed_and_preserve_bytes(self):
        listed = list_phrases(self.prefix)
        self.assertEqual([row["norm"] for row in listed], ["АНАЛИЗ СЕТИ", "СЕТЬ", "ОБЗОР", "УЗЕЛ"])
        self.assertEqual(listed[0]["components"][0]["type"], None)
        self.assertEqual(listed[1]["stats"], {"7": {"count": 4, "documents": 2}})
        report = edit_snapshot(self.prefix, [
            self.addition(),
            {"op": "update", "match": {"norm": "СЕТЬ", "rule": "статистика"}, "phrase": {"type": 0}},
            {"op": "remove", "match": {"norm": "ОБЗОР", "rule": ""}},
        ], self.destination)
        result = list_phrases(report["prefix"])
        self.assertEqual(result[1]["type"], 0)
        self.assertEqual(result[1]["stats"], listed[1]["stats"])
        self.assertEqual(result[-1]["components"][0], {"norm": "НЕЙРОННЫЙ", "type": 4})
        edited = Path(report["prefix"]).with_suffix(".phrases").read_bytes()
        self.assertTrue(edited.startswith("\r\nАНАЛИЗ СЕТИ|0|старое|АНАЛИЗ,СЕТЬ\r\n".encode()))
        self.assertIn("УЗЕЛ|0|типизация|СЕТЬ|1\r\n".encode(), edited)
        for name, data in self.original.items():
            if not name.endswith(".phrases"):
                self.assertEqual((self.destination / name).read_bytes(), data)

    def test_duplicate_conflict_and_unknown_component_abort_whole_edit(self):
        invalid = [
            self.addition(),
            {"op": "update", "match": {"norm": "ОБЗОР", "rule": ""},
             "phrase": {"norm": "СЕТЬ", "rule": "статистика"}},
            {"op": "add", "phrase": {"norm": "НОВАЯ", "rule": "",
                                     "components": [{"norm": "СЕТЬ", "type": 4}]}},
            {"op": "remove", "match": {"norm": "неизвестная", "rule": ""}},
        ]
        for operation in invalid:
            with self.subTest(operation=operation), self.assertRaises(LexiconError):
                edit_snapshot(self.prefix, [self.addition(), operation], self.destination)
            self.assertFalse(self.destination.exists())

    def test_write_failure_and_existing_target_leave_data_untouched(self):
        with patch("lexicon.phrases.os.fsync", side_effect=OSError("simulated failure")):
            with self.assertRaisesRegex(OSError, "simulated"):
                edit_snapshot(self.prefix, [self.addition()], self.destination)
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.root.glob(".klan-phrases-*")), [])
        self.destination.mkdir()
        sentinel = self.destination / "snapshot.keep"
        sentinel.write_bytes(b"existing")
        with self.assertRaisesRegex(LexiconError, "already exists"):
            edit_snapshot(self.prefix, [self.addition()], self.destination)
        self.assertEqual(sentinel.read_bytes(), b"existing")

    def test_command_line_round_trip_and_protects_phrase_file(self):
        blocked = self.run_cli("phrases", self.prefix, "-o", self.prefix.with_suffix(".phrases"))
        self.assertEqual(blocked.returncode, 2)
        completed = self.run_cli("edit-phrases", self.prefix, "-", self.destination,
                                 input=json.dumps([self.addition()]).encode())
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        listing = self.run_cli("phrases", report["prefix"])
        self.assertEqual(listing.returncode, 0, listing.stderr)
        self.assertEqual(json.loads(listing.stdout)[-1]["rule"], "проверено")

    @unittest.skipUnless(EXE and DIALING_DATA, "set KLAN_LEXICON_TEST_CLI and KLAN_DIALING_DATA")
    def test_native_cpp_reads_edited_snapshot(self):
        report = edit_snapshot(self.prefix, [self.addition()], self.destination)
        completed = subprocess.run(
            [EXE, "analyze", "--mode", "phrases", "--dictionary", DIALING_DATA, "--vocabulary", report["prefix"]],
            cwd=ROOT, input="Нейронная сеть.".encode(), capture_output=True, check=False, timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        phrases = json.loads(completed.stdout)["phrases"]
        self.assertTrue(any(p["norm"] == "НЕЙРОННЫЙ СЕТЬ" and p["rule"] == "проверено" for p in phrases))


if __name__ == "__main__":
    unittest.main()
