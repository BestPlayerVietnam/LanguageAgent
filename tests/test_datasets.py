"""Synthetic ingestion, isolation and coordinate checks for external corpora."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from languageagent.corpus import digest, split
from languageagent.datasets import (
    SOURCES,
    fact_document,
    fact_subsets,
    fingerprint,
    inscriptor_fragment,
    prepare_inscriptor,
    source_bytes,
)
from languageagent.lab_bio import blocks, parse_block


def annotation(value, label="Method", **extra):
    return {"index": 0, "class": label, "value": value, **extra}


def fragment(text, terms, relations=None):
    return {"text": text, "terms": terms, "relations": relations or []}


class ArticlesTests(unittest.TestCase):
    def test_address_and_relation_ambiguity_preserve_original(self):
        items = [
            annotation("сеть", start_pos=0),
            annotation("сеть", start_pos=5),
            annotation("сеть"),
            annotation("сеть", start_pos=1),
            annotation("ет", "Other"),
            annotation("данные"),
        ]
        source = fragment(
            "сеть сеть и Интернет",
            items,
            [
                {
                    "term1": annotation("сеть"),
                    "term2": annotation("сеть", start_pos=5),
                    "predicate": "Uses",
                }
            ],
        )
        record, status = inscriptor_fragment("text_1", 0, source)
        self.assertEqual(status["given_exact"], 2)
        self.assertEqual(record["terms"], [[0, 1], [1, 2]])
        self.assertFalse(record["ner_ok"])
        self.assertEqual(
            [r["reason"] for r in record["unresolved_entities"]],
            [
                "ambiguous_literal",
                "invalid_explicit_position",
                "ambiguous_literal",
                "missing_literal",
            ],
        )
        self.assertEqual(record["unresolved_entities"][0]["candidate_starts"], [0, 5])
        self.assertEqual(record["source_relations"], source["relations"])
        self.assertEqual(record["relation_audit"][0]["term1"]["status"], "ambiguous")
        self.assertEqual(record["relation_audit"][0]["term2"]["entity_id"], "term-1")
        self.assertFalse(record["re_ok"])
        self.assertEqual(record["relations"], [])

    def test_unicode_positions_and_literal_overlap_are_checked(self):
        row, _ = inscriptor_fragment(
            "text_1", 3, fragment("😀 А‑Б!", [annotation("А‑Б")])
        )
        term = row["entities"][0]
        self.assertEqual((term["start"], term["end"], term["tokens"]), (2, 5, [1, 4]))
        row, _ = inscriptor_fragment("text_1", 4, fragment("aaaa", [annotation("aa")]))
        self.assertEqual(row["unresolved_entities"][0]["candidate_starts"], [0, 1, 2])
        row, _ = inscriptor_fragment(
            "text_1", 4, fragment("Москва", [annotation("оск")])
        )
        self.assertEqual(
            row["unresolved_entities"][0]["reason"], "unaligned_token_boundary"
        )

    def test_rotates_article_groups_and_excludes_shared_and_partial_fragments(self):
        shared = fragment("Одинаково", [annotation("Одинаково")])
        group = {
            "text_1": [fragment("Альфа", [annotation("Альфа")]), shared],
            "text_2": [fragment("Бета", [annotation("Бета")]), shared],
            "text_3": [
                fragment("Гамма", [annotation("Гамма")]),
                fragment("X X", [annotation("X")]),
            ],
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = json.dumps({"articles": [group]}, ensure_ascii=False).encode()
            manifest = prepare_inscriptor(data, root)
            self.assertEqual(manifest["cross_article_exact_copy_groups"], 1)
            self.assertEqual(len(manifest["folds"]), 3)
            for name, policy in manifest["folds"].items():
                for stage in ("train", "val", "test"):
                    rows = split(root / name, stage, "ner")
                    self.assertEqual(
                        [row["source_doc_id"] for row in rows],
                        [policy["assignment"][stage]],
                    )
                    self.assertTrue(rows[0]["ner_ok"])

    def test_only_structural_crlf_is_normalized_for_json_source(self):
        canonical = b'{\n"text": "x\\r\\ny"\n}\n'
        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / "input.json"
            cache.write_bytes(canonical.replace(b"\n", b"\r\n"))
            with patch.dict(SOURCES["inscriptor"], sha256=digest(canonical)):
                raw = source_bytes("inscriptor", cache)
                self.assertEqual(raw, canonical)
                self.assertEqual(json.loads(raw)["text"], "x\r\ny")
                cache.write_bytes(raw.replace(b"x", b"z"))
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    source_bytes("inscriptor", cache)


class FactRuEvalTests(unittest.TestCase):
    def test_source_envelope_and_variant_labels_preserve_token_sets(self):
        files = {
            "txt": "А + Б!",
            "tokens": "10 0 1 А\n11 2 1 +\n12 4 1 Б\n13 5 1 !\n",
            "spans": "1 name 0 1 10 1 # 10 А\n1 nickname 0 1 10 1 # 10 А\n2 surname 4 1 12 1 # 12 Б",
            "objects": "1 Person 1 2 # data\n2 Org 1\n",
            "facts": "opaque original facts",
        }
        row = fact_document("book_1", "devset", files)
        self.assertEqual(row["typed_terms"], [[0, 1, "Org"], [0, 3, "Person"]])
        first = row["entities"][0]
        self.assertEqual(first["surface"], "А + Б")
        self.assertEqual(
            first["components"][0]["source_span_types"], ["name", "nickname"]
        )
        self.assertTrue(first["discontinuous"])
        self.assertEqual(row["source_facts"], files["facts"])
        files["spans"] = files["spans"].replace("surname 4 1", "surname 3 1")
        row = fact_document("book_1", "devset", files)
        self.assertFalse(row["ner_ok"])
        self.assertEqual(
            row["unresolved_entities"][0]["reason"],
            "missing_or_conflicting_source_span",
        )

    def test_dev_exact_copy_cannot_cross_into_test(self):
        def item(uid, text, partition):
            return {
                "id": uid,
                "text": text,
                "ner_ok": True,
                "source_partition": partition,
            }

        documents = [
            item("dev1", " ABC  xyz", "devset"),
            item("test1", "abc XYZ", "testset"),
        ]
        documents += [item(f"d{i}", f"extra {i}", "devset") for i in range(10)]
        documents.append(item("dev_copy", "extra 1", "devset"))
        groups, skipped = fact_subsets(documents)
        self.assertEqual(skipped, ["dev1"])
        self.assertEqual([x["id"] for x in groups["test"]], ["test1"])
        seen = {
            name: {fingerprint(x["text"]) for x in group}
            for name, group in groups.items()
        }
        self.assertFalse(seen["train"] & seen["val"])
        self.assertFalse((seen["train"] | seen["val"]) & seen["test"])


class LabBIOTests(unittest.TestCase):
    def test_header_and_punctuation_are_aligned_without_guessing(self):
        text = "# text = Модель-1.\nМодель B-TERM\n- I-TERM\n1 I-TERM\n. O\n\nещё O"
        first, second = list(blocks(text))
        row, issues = parse_block(first)
        self.assertEqual(issues, [])
        self.assertEqual(row["text"], "Модель-1.")
        self.assertEqual(row["token_offsets"], [[0, 6], [6, 7], [7, 8], [8, 9]])
        self.assertEqual(row["typed_terms"], [[0, 3, "TERM"]])
        row, _ = parse_block(second)
        self.assertIsNone(row["text"])
        self.assertIsNone(row["token_offsets"])
        self.assertEqual(row["source_line_start"], 7)

    def test_damage_and_ambiguous_provenance_are_not_repaired(self):
        for fixture, code in (
            ("# text = лишнее x\nx O", "header_surface_mismatch"),
            ("x I-TERM", "orphan_inside"),
            ("x B-TERM\ny I-TERMS", "unsupported_bio_tag"),
            ("unverified heading\nx O", "non_bio_line"),
        ):
            with self.subTest(code=code):
                row, issues = parse_block(next(blocks(fixture)))
                self.assertIsNone(row)
                self.assertEqual(issues[0]["reason"], code)


if __name__ == "__main__":
    unittest.main()
