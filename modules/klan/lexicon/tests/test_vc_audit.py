from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from lexicon.vc_audit import audit_vc

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = os.environ.get("KLAN_VC_AUDIT_SAMPLE")


def ints(*values):
    return struct.pack("<" + "I" * len(values), *(value & 0xFFFFFFFF for value in values))


def string(value):
    raw = value.encode("cp1251") + b"\0"
    return ints(len(raw)) + raw


def string_list(*values):
    return b"\x01\x00" + ints(len(values)) + b"".join(map(string, values))


def concept(ref, name, extra_stats=b""):
    return ints(ref, ref + 1, ref + 2) + string(name) + b"\x01" + ints(2, 1) + (extra_stats or ints(0))


def synthetic(version=4, *, same_words=(), components=((0, 0),), descriptor=3):
    # One morphology attribute and type, two themes, and a phrase with references to words.
    rules = string_list("С+С")
    morphology = (ints(1) + string("С") + ints(1, 0) + string("падеж") + ints(0)
                  + ints(1) + string("им") + ints(0, 0, 1) + b"\x01" + ints(0, 0, 0, 1, 0))
    themes = (ints(2, 1, -1) + b"\x01\x33\x44\x55" + ints(1000) + string("Родитель") + ints(4, 2, 0)
              + ints(2, 1001) + string("Потомок") + ints(1, 2, 1, 1000))
    statistics = ints(-1, -1000, 2, 1, -1) + string("значение") + ints(1, 1, 1000)
    word_morphology = b"\x01" + ints(0) + b"\x00"
    same = b"".join(concept(10 + 3 * index, name) + word_morphology for index, name in enumerate(same_words))
    words = (b"\x01" + ints(1) + concept(3, "пример", statistics) + word_morphology
             + ints(len(same_words)) + same + ints(2) + b"\x00\x00")
    parts = ints(len(components), *(value for part in components for value in part))
    phrases = (b"\x01" + ints(1) + concept(6, "пример фразы") + parts + ints(0, 0, 1)
               + b"\x01" + ints(0) + b"\x00")
    totals = ints(3) if version == 4 else ints(3, 4)
    synsets = ints(1, 9) + b"\x00" + ints(1, 1, 0, descriptor, 2, 3, 6)
    return bytes((ord("#"), version)) + rules + morphology + themes + words + phrases + totals + synsets


class ArchiveAuditTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.file = Path(temp.name) / "sample.vc"

    def test_archive_layout_versions_four_and_five(self):
        for version in (4, 5):
            with self.subTest(version=version):
                data = synthetic(version)
                self.file.write_bytes(data)
                result = audit_vc(self.file)
                self.assertEqual(result["audit_status"], "layout_complete", result)
                self.assertEqual(result["consumed_bytes"], len(data))
                self.assertEqual(result["remaining_bytes"], 0)
                self.assertFalse(result["verified"])
                self.assertEqual(self.file.read_bytes(), data)
                self.assertEqual(result["diagnostics"], {"theme_type_upper_bytes_ignored_by_windows_loader": 1})
                rows = {entry["name"]: entry for entry in result["sections"]}
                self.assertEqual(rows["themes"]["parent_links"], 1)
                self.assertEqual(rows["words_ordinary"]["records"], 1)
                self.assertEqual(rows["phrases_stop"]["records"], 0)
                self.assertEqual(rows["totals"].get("stored_document_total"), 4 if version == 5 else None)
                self.assertEqual(rows["synonymy"]["member_references"], 2)
                for left, right in zip(result["sections"], result["sections"][1:]):
                    self.assertEqual(left["end"], right["start"])

    def test_truncation_trailing_bytes_and_unsupported_layouts(self):
        data = synthetic()
        for supplied, state in ((data[:-1], "incomplete"), (data + b"?", "trailing_bytes"),
                                (b"#\x09" + data, "unsupported_layout"), (b"#", "unsupported_layout")):
            self.file.write_bytes(supplied)
            report = audit_vc(self.file)
            self.assertEqual(report["audit_status"], state)
            self.assertEqual(self.file.read_bytes(), supplied)
        self.file.write_bytes(b"#\x04\x01\x01" + ints(1) + ints(1000))
        self.assertEqual(audit_vc(self.file)["issue"]["section"], "semantic_rules")

    def test_command_refuses_to_replace_archive(self):
        data = synthetic()
        self.file.write_bytes(data)
        command = [sys.executable, "-B", "-m", "lexicon", "audit-vc", str(self.file)]
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, check=True)
        self.assertEqual(json.loads(completed.stdout)["audit_status"], "layout_complete")
        blocked = subprocess.run([*command, "-o", str(self.file)], cwd=ROOT, capture_output=True, check=False)
        self.assertEqual(blocked.returncode, 2)
        self.assertEqual(self.file.read_bytes(), data)

    @unittest.skipUnless(SAMPLE, "set KLAN_VC_AUDIT_SAMPLE to a local v4 or v5 archive")
    def test_real_archive_without_retaining_any_entries(self):
        source = Path(SAMPLE)
        original = sha256(source.read_bytes()).hexdigest()
        report = audit_vc(source)
        self.assertEqual(sha256(source.read_bytes()).hexdigest(), original)
        self.assertEqual(report["sha256"], original)
        self.assertEqual(report["audit_status"], "layout_complete", report)
        self.assertIn(report["version"], (4, 5))
        self.assertEqual(report["consumed_bytes"], source.stat().st_size)


if __name__ == "__main__":
    unittest.main()
