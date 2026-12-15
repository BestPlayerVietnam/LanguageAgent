import importlib.util
import json
import subprocess
import sys
import unittest

from languageagent.nlp_tools import (
    NLPToolError,
    dispatch,
    russian_dates,
    russian_dependencies,
    russian_entities,
)

SAMPLE = "15 мая 2024 года Иван Петров приехал в Москву. Компания Яндекс открыла офис."
HAS_BACKEND = importlib.util.find_spec("natasha") is not None


class RequestContract(unittest.TestCase):
    def test_allowlist_and_gold_fields_are_rejected_before_loading_a_model(self):
        with self.assertRaisesRegex(NLPToolError, "Unknown tool"):
            dispatch("read_file", {"text": "."})
        for forbidden in ("gold", "id", "terms", "relations", "path"):
            with (
                self.subTest(field=forbidden),
                self.assertRaisesRegex(NLPToolError, "only text and tokens"),
            ):
                dispatch("russian_entities", {"text": ".", forbidden: []})

    def test_supplied_tokens_cannot_skip_or_rewrite_characters(self):
        with self.assertRaisesRegex(NLPToolError, "token 0 does not match"):
            russian_entities(text="Москва", tokens=["москва"])
        with self.assertRaisesRegex(NLPToolError, "do not cover"):
            russian_dates(text="15 мая", tokens=["15"])
        with self.assertRaisesRegex(NLPToolError, "nonempty"):
            russian_dates(tokens=["", "15"])


@unittest.skipUnless(
    HAS_BACKEND, "install requirements-tools.lock in the NLP tools venv"
)
class NativeTools(unittest.TestCase):
    def assert_coordinates(self, text, span):
        self.assertEqual(text[span["start"] : span["end"]], span["surface"])
        self.assertEqual(
            text.encode("utf-8")[span["byte_start"] : span["byte_end"]].decode("utf-8"),
            span["surface"],
        )

    def test_native_entities_fixed_weights_and_known_types(self):
        result = russian_entities(text=SAMPLE)
        self.assertEqual(russian_entities(text=SAMPLE), result)
        self.assertEqual(
            [(row["label"], row["surface"]) for row in result["entities"]],
            [("PER", "Иван Петров"), ("LOC", "Москву"), ("ORG", "Яндекс")],
        )
        for item in result["tokens"] + result["entities"]:
            self.assert_coordinates(SAMPLE, item)
        for item in result["entities"]:
            left, right = item["token_start"], item["token_end"]
            self.assertEqual(result["tokens"][left]["start"], item["start"])
            self.assertEqual(result["tokens"][right - 1]["end"], item["end"])

    def test_native_dates_full_partial_and_nonexact_projection(self):
        text = "15 мая 2024 года. В 2025 году команда продолжит работу."
        words = [
            "15",
            "мая",
            "2024",
            "года.",
            "В",
            "2025",
            "году",
            "команда",
            "продолжит",
            "работу.",
        ]
        items = russian_dates(text=text, tokens=words)["dates"]
        self.assertEqual(len(items), 2)
        self.assertEqual(
            (items[0]["iso"], items[0]["calendar_valid"]), ("2024-05-15", True)
        )
        self.assertEqual((items[0]["token_start"], items[0]["token_end"]), (None, None))
        self.assertEqual(
            (items[1]["year"], items[1]["month"], items[1]["iso"]), (2025, None, None)
        )
        self.assertEqual((items[1]["token_start"], items[1]["token_end"]), (5, 7))
        for item in items:
            self.assert_coordinates(text, item)

    def test_date_calendar_validation_uses_standard_library(self):
        items = russian_dates(text="Договор подписан 31 февраля 2024 года.")["dates"]
        self.assertEqual(
            (items[0]["year"], items[0]["month"], items[0]["day"]), (2024, 2, 31)
        )
        self.assertIsNone(items[0]["iso"])
        self.assertFalse(items[0]["calendar_valid"])

    def test_entities_with_nonexact_terminal_boundaries_keep_original_offsets(self):
        text = "Иван Петров приехал в Москву."
        result = russian_entities(
            text=text, tokens=["Иван Петров приехал", "в", "Москву."]
        )
        self.assertEqual(
            [
                (row["label"], row["token_start"], row["token_end"])
                for row in result["entities"]
            ],
            [("PER", None, None), ("LOC", None, None)],
        )
        for item in result["entities"]:
            self.assert_coordinates(text, item)

    def test_dependencies_preserve_terminal_indices_and_sentence_roots(self):
        first = ["Иван", "пишет", "письмо", "."]
        second = ["Анна", "читает", "книгу", "."]
        tokens = first + second
        text = " \tИван пишет письмо.\r\nАнна читает книгу.  "
        result = russian_dependencies(text=text, tokens=tokens)
        self.assertEqual([item["surface"] for item in result["tokens"]], tokens)
        self.assertEqual(
            [row["dependent"] for row in result["dependencies"]],
            list(range(len(tokens))),
        )
        self.assertEqual(
            [
                (row["dependent"], row["relation"])
                for row in result["dependencies"]
                if row["head"] is None
            ],
            [(1, "root"), (5, "root")],
        )
        self.assertEqual(
            [(span["token_start"], span["token_end"]) for span in result["sentences"]],
            [(0, 4), (4, 8)],
        )
        for item in result["tokens"] + result["sentences"]:
            self.assert_coordinates(text, item)
        for row in result["dependencies"]:
            if row["head"] is not None:
                span = result["sentences"][row["sentence_index"]]
                self.assertLessEqual(span["token_start"], row["head"])
                self.assertLess(row["head"], span["token_end"])

    def test_sentence_split_inside_a_supplied_token_is_explicit_error(self):
        text = "Иван пишет. Анна читает."
        with self.assertRaisesRegex(NLPToolError, "sentence boundaries"):
            russian_dependencies(
                text=text, tokens=["Иван", "пишет. Анна", "читает", "."]
            )

    def test_tokens_only_uses_space_joined_coordinates(self):
        tokens = ["Иван", "Петров", "приехал", "в", "Москву", "."]
        result = russian_entities(tokens=tokens)
        self.assertEqual(result["coordinate_source"], "space_joined_tokens")
        for item in result["tokens"] + result["entities"]:
            self.assert_coordinates(" ".join(tokens), item)

    def test_empty_inputs_return_empty_results(self):
        for tool, collection in (
            ("russian_entities", "entities"),
            ("russian_dependencies", "dependencies"),
            ("russian_dates", "dates"),
        ):
            with self.subTest(tool=tool):
                self.assertEqual(dispatch(tool, {"text": " \t\r\n"})[collection], [])

    def test_jsonl_stops_on_bad_line_with_only_json_results_on_stdout(self):
        command = [
            sys.executable,
            "-B",
            "-m",
            "languageagent.nlp_tools",
            "russian_entities",
            "--jsonl",
        ]
        lines = [
            {"text": SAMPLE},
            {"text": "Анна приехала в Москву."},
            {"gold": []},
            {"text": "Иван"},
        ]
        data = "".join(
            json.dumps(line, ensure_ascii=False) + "\n" for line in lines
        ).encode()
        result = subprocess.run(command, input=data, capture_output=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"Request 3:", result.stderr)
        answers = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(answers), 2)
        self.assertEqual(answers[0]["entities"][0]["label"], "PER")
        self.assertTrue(answers[1]["entities"])
