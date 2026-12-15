from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from lexicon.model import LexiconError
from lexicon.vc_records import export_vc
from lexicon.tests.test_vc_audit import ROOT, SAMPLE, ints, string, synthetic


BUCKETS = ("ordinary", "stop", "deleted")


def counted_ints(values):
    return ints(len(values), *values)


def binary_record(section, record, text):
    """Reassemble each stored record, independently of the archive reader."""
    if section == "semantic_rules":
        return text(record["name"])
    if section == "themes":
        stored_type = record["stored_type_hex"]
        type_field = b"" if stored_type is None else ints(-1) + bytes.fromhex(stored_type)
        return (ints(record["persistent_ref"]) + type_field + ints(record["theme_id"]) + text(record["name"])
                + ints(record["document_count"], record["word_count"]) + counted_ints(record["parent_ids"]))
    if section == "synonymy":
        return (ints(record["persistent_ref"]) + bytes([record["default_condition"]])
                + counted_ints(record["included_theme_refs"]) + counted_ints(record["excluded_theme_refs"])
                + ints(record["descriptor_ref"]) + counted_ints(record["member_refs"]))

    is_word = section.startswith("words_")
    refs = record["persistent_refs"]
    groups = record["parameter_groups"]
    statistics = record["statistics"]
    data = bytearray(ints(refs["concept_interface"], refs["word_interface" if is_word else "phrase_interface"],
                          refs["concept_base"]))
    data.extend(text(record["normal_form"]))
    data.append(record["legacy_type_bits"])
    data.extend(ints(record["occurrence_count"], record["document_count"],
                     len(statistics) if groups is None else -len(statistics)))
    for stat in statistics:
        data.extend(ints(stat["theme_key"], stat["occurrence_count"], stat["document_count"], stat["expert_norm"]))
        if stat["theme_key"] < 0:
            data.extend(text(stat["parameter_value"]))
    if groups is not None:
        data.extend(ints(len(groups)))
        for group in groups:
            data.extend(counted_ints(group))
    if is_word:
        data.extend(bytes([record["morphology_type_id"]]) + ints(record["paradigm_id"]) + bytes([record["flex_byte"]]))
    else:
        parts = record["components"]
        data.extend(ints(len(parts)))
        for part in parts:
            data.extend(ints(BUCKETS.index(part["word_bucket"]), part["word_index"]))
        data.extend(ints(record["rule_index"]))
    return bytes(data)


class ArchiveRecordTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.archive = Path(temporary.name) / "archive.vc"

    def assert_byte_roundtrip(self, data, export):
        encoding = export["text_encoding"]

        def text(field):
            raw = bytes.fromhex(field["raw_hex"])
            if encoding is None:
                self.assertNotIn("text", field)
            else:
                self.assertEqual(field["text"].encode(encoding), raw)
            offset = field["offset"]
            encoded = ints(len(raw) + 1) + raw + b"\0"
            self.assertTrue(data[offset - 4:offset + len(raw) + 1] == encoded,
                            f"Text field differs at byte {offset}")
            return encoded

        for section, records in export["records"].items():
            for record in records:
                start, end = record["start"], record["end"]
                self.assertTrue(data[start:end] == binary_record(section, record, text),
                                f"{section} record differs at byte {start}")

    def test_versions_roundtrip_and_resolve_typed_links(self):
        for version in (4, 5):
            with self.subTest(version=version):
                data = synthetic(version)
                self.archive.write_bytes(data)
                exported = export_vc(self.archive, encoding="windows-1251")
                self.assertEqual(exported["text_encoding"], "cp1251")
                self.assert_byte_roundtrip(data, exported)
                records = exported["records"]
                parent, child = records["themes"]
                (word,) = records["words_ordinary"]
                (phrase,) = records["phrases_ordinary"]
                (synset,) = records["synonymy"]
                self.assertEqual(parent["stored_type_hex"], "01334455")
                self.assertEqual(child["parent_starts"], [parent["start"]])
                self.assertEqual(child["theme_type"], 1)
                self.assertEqual(child["theme_type_name"], "THEME_TYPE_STAT")
                self.assertIsNone(child["stored_type_hex"])
                self.assertEqual(word["legacy_type_flags"], ["same_exists"])
                self.assertEqual(word["statistics"][0]["theme_start"], parent["start"])
                self.assertEqual(word["parameter_group_theme_starts"], [[parent["start"]]])
                self.assertEqual(phrase["components"][0]["word_start"], word["start"])
                self.assertEqual(phrase["rule_start"], records["semantic_rules"][0]["start"])
                self.assertEqual(synset["included_theme_starts"], [parent["start"]])
                self.assertEqual(synset["descriptor_start"], word["start"])
                self.assertEqual(synset["member_starts"], [word["start"], phrase["start"]])

    def test_secondary_order_matches_the_writer_and_preserves_unresolved_fields(self):
        self.archive.write_bytes(synthetic(same_words=("ёлка", "ёлка", "арбуз"),
                                           components=((0, 1), (0, 2), (0, 3), (2, 5)), descriptor=4))
        export = export_vc(self.archive, encoding="cp1251")
        self.assertEqual(export["unordered_same_word_tables"], [])
        records = export["records"]
        parts = records["phrases_ordinary"][0]["components"]
        same = records["words_ordinary"][1:]
        self.assertEqual([record["table"] for record in same], ["same"] * 3)
        self.assertEqual([part["word_start"] for part in parts], [row["start"] for row in same] + [None])
        self.assertEqual(parts[-1], {"word_bucket": "deleted", "word_index": 5,
                                      "word_start": None, "link_status": "outside_word_table"})
        self.assertEqual(records["synonymy"][0]["descriptor_ref"], 4)
        self.assertIsNone(records["synonymy"][0]["descriptor_start"])

        self.archive.write_bytes(synthetic(same_words=("арбуз", "ёлка"), components=((0, 1),)))
        export = export_vc(self.archive, sections=["phrases_ordinary"])
        self.assertEqual(export["unordered_same_word_tables"], ["ordinary"])
        (part,) = export["records"]["phrases_ordinary"][0]["components"]
        self.assertEqual(part["link_status"], "unordered_same_table")
        self.assertEqual(part["word_index"], 1)
        self.assertIsNone(part["word_start"])

    def test_raw_view_and_strict_encoding_are_independent_of_locale(self):
        data = synthetic().replace(string("С+С"), ints(4) + b"\x98+?\0", 1)
        self.archive.write_bytes(data)
        result = export_vc(self.archive)
        self.assertIsNone(result["text_encoding"])
        self.assert_byte_roundtrip(data, result)
        with self.assertRaisesRegex(LexiconError, r"semantic_rules at byte \d+"):
            export_vc(self.archive, encoding="cp1251")
        with self.assertRaisesRegex(LexiconError, "unknown text encoding"):
            export_vc(self.archive, encoding="base64_codec")
        result = export_vc(self.archive, encoding="cp1251", sections=["themes"])
        self.assertEqual(list(result["records"]), ["themes"])

    def test_cli_export_protects_archive_and_prior_output_on_failure(self):
        data = synthetic()
        self.archive.write_bytes(data)
        output = self.archive.with_suffix(".json")
        command = [sys.executable, "-B", "-m", "lexicon", "export-vc", str(self.archive)]
        run = subprocess.run([*command, "--section", "themes", "--encoding", "cp1251", "-o", str(output)],
                             cwd=ROOT, capture_output=True, check=True)
        self.assertEqual(run.stdout, b"")
        prior = output.read_bytes()
        self.assertEqual(json.loads(prior)["records"]["themes"][0]["name"]["text"], "Родитель")
        for options in (("-o", str(self.archive)), ("-o", str(output), "--encoding", "ascii"), ()):
            failed = subprocess.run([*command, *options], cwd=ROOT, capture_output=True, check=False)
            self.assertEqual(failed.returncode, 2)
            self.assertEqual(failed.stdout, b"")
            self.assertEqual(output.read_bytes(), prior)
            self.assertEqual(self.archive.read_bytes(), data)

        for invalid in (data[:-1], data + b"?", b"#\x03" + data):
            self.archive.write_bytes(invalid)
            failed = subprocess.run([*command, "-o", str(output)], cwd=ROOT, capture_output=True, check=False)
            self.assertEqual(failed.returncode, 2)
            self.assertEqual(output.read_bytes(), prior)
            self.assertEqual(self.archive.read_bytes(), invalid)

    @unittest.skipUnless(SAMPLE, "set KLAN_VC_AUDIT_SAMPLE to a local v4 or v5 archive")
    def test_real_archive_roundtrip_after_json_serialization(self):
        source = Path(SAMPLE)
        data = source.read_bytes()
        checksum = sha256(data).hexdigest()
        command = [sys.executable, "-B", "-m", "lexicon", "export-vc", str(source), "-o", "-"]
        encoding = os.environ.get("KLAN_VC_TEST_ENCODING")
        if encoding:
            command.extend(["--encoding", encoding])
        result = subprocess.run(command, cwd=ROOT, capture_output=True, check=True)
        export = json.loads(result.stdout)
        report = {row["name"]: row for row in export["source"]["sections"]}
        for section, records in export["records"].items():
            self.assertEqual(len(records), report[section]["records"])
        self.assert_byte_roundtrip(data, export)
        self.assertEqual(sha256(source.read_bytes()).hexdigest(), checksum)


if __name__ == "__main__":
    unittest.main()
