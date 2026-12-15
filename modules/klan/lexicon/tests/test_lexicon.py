import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from lexicon import (
    Lexicon, LexiconError, SCHEMA, enrich_analysis, export_rdf_xml, import_klan_snapshot,
    import_rdf_xml, inspect_vc, load_json, theme_class_id,
)
from lexicon.io import parse_json


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "lexicon" / "example.ru.json"


def lexicon(**entries):
    return Lexicon({"schema": SCHEMA, **entries})


def class_row(identifier, parents=(), **attributes):
    return {"id": identifier, "label": identifier, "parents": list(parents), "attributes": attributes}


def sense(identifier, forms, **fields):
    return {"id": identifier, "forms": forms, **fields}


def word(surface, norm, *, start=0, pos="СУЩ", variants=None):
    return {
        "kind": "word", "surface": surface, "norm": norm, "pos": pos, "start": start,
        "end": start + len(surface.encode("utf-8")), "variants": variants or [],
    }


def variant(norm, pos, *tags):
    return {"norm": norm, "pos": pos, "gram_tags": list(tags)}


def cli(*args, input=None):
    return subprocess.run(
        [sys.executable, "-B", "-m", "lexicon", *map(str, args)],
        cwd=ROOT, input=input, capture_output=True, check=False,
    )


class HierarchyTests(unittest.TestCase):
    def test_multiple_inheritance_provenance_conflict_and_override(self):
        dictionary = lexicon(
            attributes=[{"id": "носитель", "type": "string"}, {"id": "код", "type": "integer"}],
            classes=[
                class_row("верх", (), носитель="нет", код=3),
                class_row("лево", ["верх"], носитель="цифровой", код=4),
                class_row("право", ["верх"], носитель="физический", код=4),
                class_row("низ", ["лево", "право", "верх"]),
                class_row("подкласс", ["низ"], носитель="цифровой"),
            ],
            senses=[
                sense("общий", ["сущность"], classes=["низ"]),
                sense("уточненный", ["уточненный"], classes=["подкласс", "верх"]),
            ],
        )
        self.assertEqual(dictionary.ancestors("низ"), ["верх", "лево", "право"])
        attributes = dictionary.effective_attributes("общий")
        self.assertEqual(attributes["values"], {"код": 4})
        self.assertEqual(attributes["sources"]["код"], [
            {"entity": "class", "id": "лево"}, {"entity": "class", "id": "право"}
        ])
        self.assertEqual(attributes["conflicts"]["носитель"], [
            {"class_id": "лево", "value": "цифровой"}, {"class_id": "право", "value": "физический"},
        ])
        refined = dictionary.effective_attributes("уточненный")
        self.assertFalse(refined["conflicts"])
        self.assertEqual(refined["values"]["носитель"], "цифровой")

    def test_cycles_and_dangling_references_are_rejected_atomically(self):
        for classes in (
            [class_row("a", ["a"])],
            [class_row("tail", ["a"]), class_row("a", ["b"]), class_row("b", ["a"])],
        ):
            with self.assertRaisesRegex(LexiconError, "cycle:"):
                lexicon(classes=classes)
        dictionary = lexicon(classes=[class_row("a"), class_row("b", ["a"])])
        with self.assertRaisesRegex(LexiconError, "unknown id 'a'"):
            dictionary.with_changes(remove={"classes": ["a"]})
        self.assertEqual(dictionary.ancestors("b"), ["a"])
        updated = dictionary.with_changes(remove={"classes": ["a"]}, upsert={"classes": [class_row("b")]})
        self.assertEqual(updated.ancestors("b"), [])

    def test_typed_values(self):
        attributes = [
            {"id": "i", "type": "integer"}, {"id": "n", "type": "number"}, {"id": "b", "type": "boolean"},
            {"id": "e", "type": "enum", "choices": ["класс"]}, {"id": "c", "type": "class"},
            {"id": "s", "type": "sense", "multiple": True},
        ]
        dictionary = lexicon(
            attributes=attributes,
            classes=[class_row("тема")],
            senses=[sense("смысл", ["смысл"], attributes={"i": 2, "n": 1.5, "b": False,
                         "e": "класс", "c": "тема", "s": ["смысл"]})],
        )
        values = dictionary.effective_attributes("смысл")["values"]
        self.assertEqual(values["s"], ["смысл"])
        values["s"].clear()
        self.assertEqual(dictionary.effective_attributes("смысл")["values"]["s"], ["смысл"])
        for key, bad in (("i", True), ("n", False), ("b", 1), ("e", "иной"), ("c", "нет"), ("s", "смысл")):
            with self.subTest(key=key), self.assertRaises(LexiconError):
                dictionary.with_changes(upsert={"senses": [sense("смысл", ["смысл"], attributes={key: bad})]})
        with self.assertRaises(LexiconError):
            Lexicon(None)


class SearchResolutionTests(unittest.TestCase):
    def setUp(self):
        self.dictionary = load_json(EXAMPLE)

    def test_russian_polysemy_and_ancestral_context(self):
        self.assertEqual({entry["id"] for entry in self.dictionary.search("  КЛЮЧ ")},
                         {"key-crypto", "key-spring"})
        self.assertEqual([entry["id"] for entry in self.dictionary.search("клю", mode="prefix", class_id="abstract-object")],
                         ["key-aes-256", "key-crypto"])
        self.assertEqual([entry["id"] for entry in self.dictionary.search("подземной", mode="text")], ["key-spring"])
        self.assertEqual(self.dictionary.resolve("ключ")["status"], "insufficient_evidence")
        self.assertEqual(self.dictionary.resolve("ключ", contexts=["cryptography"])["selected"], "key-crypto")
        self.assertEqual(self.dictionary.resolve("ключ", contexts=["hydrology"])["selected"], "key-spring")
        self.assertEqual(self.dictionary.resolve("ключ", contexts=["cybersecurity", "hydrology"])["status"], "ambiguous")

    def test_equal_distance_excludes_and_local_mark_overrides(self):
        dictionary = lexicon(
            classes=[class_row("a"), class_row("b"), class_row("c", ["a", "b"]), class_row("d", ["c"])],
            senses=[sense("value", ["термин"], context={"default": False, "include": ["a", "d"], "exclude": ["b"]})],
        )
        self.assertEqual(dictionary.resolve("термин", contexts=["c"])["status"], "unmatched")
        self.assertEqual(dictionary.resolve("термин", contexts=["d"])["selected"], "value")

    def test_selectors_use_one_morphological_variant_and_typed_features(self):
        dictionary = lexicon(senses=[
            sense("steel", ["сталь"], selector={"kind": "word", "pos": ["СУЩ"], "gram_tags": ["рд"],
                                               "features": {"металл": {"найден": True}}}),
            sense("become", ["стать"], selector={"pos": ["ГЛ"], "gram_tags": ["мн"]}),
        ])
        mentions = word("стали", "СТАЛЬ", variants=[variant("СТАЛЬ", "СУЩ", "мн"),
                                                      variant("СТАТЬ", "ГЛ", "мн", "рд")])
        self.assertEqual(dictionary.resolve(mentions, features={"металл": {"найден": True}})["selected"], "become")
        mentions["variants"][0]["gram_tags"].append("рд")
        self.assertEqual(dictionary.resolve(mentions)["status"], "insufficient_evidence")
        self.assertEqual(dictionary.resolve(mentions, features={"металл": {"найден": 1}})["selected"], "become")
        self.assertEqual(dictionary.resolve(mentions, features={"металл": {"найден": True}})["status"], "ambiguous")
        no_evidence = dictionary.resolve("сталь")
        self.assertEqual(no_evidence["status"], "insufficient_evidence")

    def test_relations_expose_both_neighbor_directions_and_context(self):
        dictionary = self.dictionary.with_changes(upsert={"relations": [{
            "id": "related", "source": "key-spring", "target": "key-crypto", "type": "contrasted_with",
            "context": {"default": False, "include": ["hydrology"]},
        }]})
        self.assertEqual({edge["id"] for edge in dictionary.sense("key-crypto")["relations"]},
                         {"related", "aes-instance-of-key"})
        self.assertEqual([edge["id"] for edge in dictionary.sense("key-crypto", context="cryptography")["relations"]],
                         ["aes-instance-of-key"])


class SnapshotTests(unittest.TestCase):
    def _fixture(self, folder):
        prefix = folder / "словарь.v2"
        paths = {}
        for suffix, contents in (
            (".words", "КЛЮЧ|1|2|4|1|9|3|2:5\nКЛЮЧ|2\nШИФРОВАНИЕ|1\nСТАРЫЙ|4\n"),
            (".phrases", "КЛЮЧ ШИФРОВАНИЕ|1|СУЩ+СУЩ|КЛЮЧ,ШИФРОВАНИЕ|2,1\nСТАРЫЙ КЛЮЧ|1|ПРИЛ+СУЩ|СТАРЫЙ,КЛЮЧ\n"),
            (".themes", "2|Криптография|0|0|3|8\n8|Шифрование|0|2\n9|Гидрология|2|0\n"),
            (".syn", "КРИПТОКЛЮЧ|КЛЮЧ|0|2|9\nРОДНИК|КЛЮЧ|0|9|2\nЗАПИСЬ|ФИКСАЦИЯ\n"),
            ("_stop.words", "И|0\n"),
        ):
            path = folder / ("словарь" + suffix)
            path.write_text(contents, encoding="utf-8")
            paths[path] = path.read_bytes()
        return prefix, paths

    def test_native_snapshot_fields_and_read_only(self):
        with TemporaryDirectory() as directory:
            prefix, paths = self._fixture(Path(directory))
            dictionary = import_klan_snapshot(prefix)
            self.assertEqual(dictionary.ancestors(theme_class_id(8)), [theme_class_id(2)])
            self.assertEqual(dictionary.search("ФИКСАЦИЯ")[0]["label"], "ЗАПИСЬ")
            words = [row for row in dictionary.search("КЛЮЧ") if row.get("fallback")]
            self.assertEqual({row["attributes"]["klan:concept_type"] for row in words}, {1, 2})
            noun = next(row for row in words if row["attributes"]["klan:concept_type"] == 1)
            self.assertEqual(noun["attributes"]["klan:df"], 3)
            self.assertEqual(noun["metadata"]["klan"]["theme_frequencies"], {"2": 5})
            self.assertTrue(dictionary.search("И")[0]["classes"][0].endswith(":stop"))
            typed = dictionary.search("ключ шифрование")[0]
            older = dictionary.search("старый ключ")[0]
            self.assertEqual(typed["relations"][0]["target"], words[1]["id"])
            self.assertEqual(older["relations"][1]["target"], words[0]["id"])
            self.assertEqual({path: path.read_bytes() for path in paths}, paths)

    def test_enrichment_matches_native_lemmas_and_preserves_ranges(self):
        with TemporaryDirectory() as directory:
            prefix, _ = self._fixture(Path(directory))
            dictionary = import_klan_snapshot(prefix)
            text = "О ключах"
            analysis = {"offset_unit": "utf8_bytes", "themes": [{"theme_id": 8, "is_result": True}],
                        "mentions": [word("ключах", "КЛЮЧ", start=len("О ".encode("utf-8")))], "words": []}
            enriched = enrich_analysis(dictionary, analysis)
            hit = enriched["mentions"][0]
            self.assertEqual(hit["lexicon"]["status"], "resolved")
            self.assertEqual(hit["lexicon"]["context_source"], "klan_themes")
            self.assertEqual(hit["lexicon"]["candidates"][0]["label"], "КРИПТОКЛЮЧ")
            self.assertEqual(text.encode("utf-8")[hit["start"]:hit["end"]].decode(), "ключах")
            self.assertNotIn("lexicon", analysis["mentions"][0])
            other = enrich_analysis(dictionary, analysis, contexts=[theme_class_id(9)])
            self.assertEqual(other["mentions"][0]["lexicon"]["candidates"][0]["label"], "РОДНИК")
            with self.assertRaisesRegex(LexiconError, "offset_unit"):
                enrich_analysis(dictionary, {"mentions": []})

    def test_reject_bad_typed_component(self):
        with TemporaryDirectory() as directory:
            prefix, _ = self._fixture(Path(directory))
            prefix.with_suffix(".phrases").write_text("КЛЮЧ|1|СУЩ|КЛЮЧ|8", encoding="utf-8")
            with self.assertRaisesRegex(LexiconError, "unknown typed component"):
                import_klan_snapshot(prefix)


class InterchangeTests(unittest.TestCase):
    def test_rdf_owl_round_trip_with_conflict_and_context(self):
        dictionary = load_json(EXAMPLE)
        rdf = export_rdf_xml(dictionary)
        for item in (b"<owl:Ontology", b"<rdfs:subClassOf", b"<skos:prefLabel",
                     b"<rdf:Statement", b"<owl:ObjectProperty", b"<klan:assignment"):
            self.assertIn(item, rdf)
        self.assertEqual(import_rdf_xml(rdf).to_dict(), dictionary.to_dict())
        with self.assertRaisesRegex(LexiconError, "document type"):
            import_rdf_xml(b'<!DOCTYPE rdf:RDF [<!ENTITY test "value">]><rdf:RDF/>')

    def test_import_small_external_owl(self):
        rdf = """<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
           xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#" xmlns:owl="http://www.w3.org/2002/07/owl#"
           xmlns:skos="http://www.w3.org/2004/02/skos/core#">
          <owl:Class rdf:about="urn:science"><rdfs:label xml:lang="ru">Наука</rdfs:label></owl:Class>
          <owl:Class rdf:about="urn:methods"><rdfs:subClassOf rdf:resource="urn:science"/></owl:Class>
          <skos:Concept rdf:about="urn:method">
            <rdf:type rdf:resource="urn:methods"/>
            <skos:prefLabel xml:lang="en">Method</skos:prefLabel>
            <skos:prefLabel xml:lang="ru">Метод</skos:prefLabel>
            <skos:altLabel>Способ</skos:altLabel>
          </skos:Concept>
        </rdf:RDF>"""
        dictionary = import_rdf_xml(rdf)
        self.assertEqual(dictionary.sense("urn:method")["forms"], ["Метод", "Method", "Способ"])
        self.assertEqual(dictionary.search("способ", class_id="urn:science")[0]["id"], "urn:method")

    def test_inspect_header_preserves_input_and_does_not_claim_valid_vocabulary(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "архив.vc"
            for data, status, version in (
                (b"#\x05broken", "recognized_marker", 5),
                (b"#\xff", "unsupported_version", 255),
                (b"bare", "unmarked_version_0_candidate", None),
                (b"#", "truncated_header", None),
            ):
                path.write_bytes(data)
                result = inspect_vc(path)
                self.assertEqual((result["status"], result["version"], result["verified"]), (status, version, False))
                self.assertEqual(path.read_bytes(), data)
            with self.assertRaisesRegex(LexiconError, "separate binary format"):
                import_klan_snapshot(path)

    def test_cli_russian_round_trip_and_atomic_invalid_patch(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            output = base / "словарь.json"
            rdf = cli("export", EXAMPLE, "--format", "owl")
            self.assertEqual(rdf.returncode, 0, rdf.stderr)
            back = cli("import-rdf", "-", "-o", output, input=rdf.stdout)
            self.assertEqual(back.returncode, 0, back.stderr)
            original = output.read_bytes()
            patch = b'{"remove":{"classes":["science"]}}'
            bad = cli("update", output, "-", "-o", output, input=patch)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(output.read_bytes(), original)
            response = cli("resolve", output, "ключ", "--context", "cryptography")
            self.assertEqual(response.returncode, 0, response.stderr)
            self.assertEqual(json.loads(response.stdout)["selected"], "key-crypto")
            with self.assertRaisesRegex(LexiconError, "duplicate property"):
                parse_json('{"classes": [], "classes": []}')


NATIVE_CLI = os.environ.get("KLAN_LEXICON_TEST_CLI")
DIALING_DATA = os.environ.get("KLAN_DIALING_DATA")


@unittest.skipUnless(NATIVE_CLI and DIALING_DATA, "set KLAN_LEXICON_TEST_CLI and KLAN_DIALING_DATA")
class NativeCliTests(unittest.TestCase):
    def test_real_analyze_preserves_unicode_byte_ranges_and_resolves_phrase(self):
        text = "«Криптографический ключ» хранится отдельно."
        result = cli("analyze", EXAMPLE, "-", "--klan-cli", NATIVE_CLI,
                     "--dialing", DIALING_DATA, "--context", "cryptography", input=text.encode("utf-8"))
        self.assertEqual(result.returncode, 0, result.stderr)
        analysis = json.loads(result.stdout)
        self.assertEqual(analysis["lemmatizer"], "dialing")
        self.assertTrue(analysis["mentions"])
        phrase_matches = []
        for item in analysis["mentions"]:
            self.assertEqual(text.encode("utf-8")[item["start"]:item["end"]].decode(), item["surface"])
            if item["kind"] == "phrase" and item["lexicon"]["selected"] == "key-crypto":
                phrase_matches.append(item)
        self.assertEqual([item["surface"] for item in phrase_matches], ["Криптографический ключ"])


if __name__ == "__main__":
    unittest.main()
