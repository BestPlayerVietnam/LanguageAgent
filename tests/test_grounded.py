import json
import unittest
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.grounded import PairedJournal, decode_words, read_pairs, word_pattern
from experiments.tagged.codec import render
from experiments.tagged.sequence import decode_string
from languageagent.corpus import read


class GroundedTest(unittest.TestCase):
    def test_failure_at_any_step_separate_from_scoring(self):
        from experiments.grounded import strict_metrics

        gold = Counter([(1, 3), (5, 6)])
        out = Counter([(1, 3), (4, 6)])
        for flags in (
            [False],
            [True, False, True],
            [False, True, True],
            [True, True, False],
        ):
            failure = strict_metrics(gold, out, flags)
            self.assertEqual(
                (
                    failure["tp"],
                    failure["fp"],
                    failure["fn"],
                    failure["attributed_to_failure"],
                ),
                (0, 0, 2, 2),
            )
        good = strict_metrics(gold, out, [True, True, True])
        self.assertEqual(
            (good["tp"], good["fp"], good["fn"], good["attributed_to_failure"]),
            (1, 1, 1, 0),
        )
        self.assertEqual(out.total(), 2)

    def test_decode_equivalence_all_labels(self):
        tokens = ("А", "А", "B", ".")
        for first in "BO":
            for tail in product("BIO", repeat=3):
                tags = (first, *tail)
                numbered = " ".join(f"{i} {t}" for i, t in enumerate(tags, 1))
                pairs = " ".join(f"{w} {t}" for w, t in zip(tokens, tags, strict=True))
                self.assertEqual(
                    decode_words(json.dumps(pairs), tokens),
                    decode_string(json.dumps(numbered), len(tokens)),
                )

    def test_all_label_and_separator_patterns_preserve_decisions(self):
        # Synthetic controls. A wrong B/I/O must survive even beside punctuation.
        words = ("O", ",", "B", "B")
        for first, tail, separators in product(
            "BO", product("BIO", repeat=3), product(("", " "), repeat=3)
        ):
            labels = (first, *tail)
            raw = "".join(
                sep + word + " " + label
                for sep, word, label in zip(
                    ("", *separators), words, labels, strict=True
                )
            )
            index = " ".join(f"{i} {label}" for i, label in enumerate(labels, 1))
            spans, strict = read_pairs(json.dumps(raw), words)
            self.assertEqual(strict, all(separators))
            self.assertEqual(spans, decode_string(json.dumps(index), 4))

    def test_separate_spacing_diagnostic(self):
        tokens = ("А", ",", "B")
        normal = json.dumps("А B , O B B")
        tight = json.dumps("А B, O B B")
        expected = decode_words(normal, tokens)
        with self.assertRaises(ValueError):
            decode_words(tight, tokens)
        self.assertEqual(read_pairs(normal, tokens), (expected, True))
        self.assertEqual(read_pairs(tight, tokens), (expected, False))
        for broken in (
            "А B, OB",
            "А B , O  B B",
            "А B, O B B ",
            "А B. O B B",
            "А I, O B B",
            "А B, O B X",
            "А B, OB B.",
        ):
            with self.assertRaises(ValueError):
                read_pairs(json.dumps(broken), tokens)

    def test_literals_and_incomplete_answers(self):
        tokens = ("[знак]", "x.*", "?", "(", ")", "\\", '"')
        valid = " ".join(w + " B" for w in tokens)
        self.assertEqual(len(decode_words(json.dumps(valid), tokens)), len(tokens))
        for bad in (
            valid.replace("x.*", "x12"),
            valid.replace(" B", " I", 1),
            valid + "\n",
            valid + " ?",
            valid[:-2],
            valid.replace(" B", "  B"),
            valid.split(),
            None,
        ):
            with self.assertRaises(ValueError):
                decode_words(json.dumps(bad), tokens)
        for bad in ((), ("",), ("x y",), ("\n",)):
            with self.assertRaises(ValueError):
                word_pattern(bad)

    def test_cannot_reuse_first_turn_with_different_body(self):
        from unittest.mock import patch

        def loop(messages, send, model, task_id):
            return send(messages)

        with (
            TemporaryDirectory() as d,
            patch(
                "experiments.grounded.native_request",
                side_effect=lambda _, actual: actual,
            ),
        ):
            p = {
                "mode": "fixture",
                "routes": {"k": {"model": "fixture/k", "tag": "fixture"}},
                "settings": {"seed": 42},
            }
            journal = PairedJournal(Path(d), p, "k", loop)
            view = {"id": "doc", "tokens": ["А", "."]}
            journal.tokens = {"doc": tuple(view["tokens"])}
            common = {"phase": "application", "slot": "first", "uid": "doc"}

            def call(arm, role="semantic"):
                return journal.tag({**common, "arm": arm}, render(view, role=role), 2)

            with self.assertRaises(ValueError):
                call("word/cascade")
            a = call("word/specialists")
            self.assertEqual(a, call("word/cascade"))
            with self.assertRaises(ValueError):
                call("word/cascade", "changed")
            b = call("index/specialists")
            self.assertNotEqual(a["event"], b["event"])
            self.assertEqual(len(journal.used), 2)

            def body(step):
                return read(Path(d) / "events/k" / (step["event"] + ".json"))["body"]

            self.assertEqual(body(a)["messages"][1:], body(b)["messages"][1:])
            self.assertNotIn("doc", json.dumps(body(a)["messages"]))


if __name__ == "__main__":
    unittest.main()
