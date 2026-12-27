"""Contract tests. All inputs are synthetic."""

import json
import re
import unittest
from itertools import pairwise, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.tagged.codec import decode, encode, pattern, render, tag_body
from experiments.tagged.sequence import SequenceJournal, decode_string
from experiments.tagged.wire import Journal


class Codec(unittest.TestCase):
    def test_full_language_including_adjacent_mentions(self):
        for n in range(1, 7):
            seen = set()
            for suffix in product("BIO", repeat=n - 1):
                for first in "BO":
                    string = " ".join(
                        f"{i} {tag}" for i, tag in enumerate((first,) + suffix, 1)
                    )
                    self.assertRegex(string, pattern(n))
                    spans = decode(json.dumps({"tags": string}), n)
                    self.assertTrue(all(0 <= a < b <= n for a, b in spans))
                    self.assertTrue(
                        all(left[1] <= right[0] for left, right in pairwise(spans))
                    )
                    self.assertEqual(
                        decode(json.dumps({"tags": encode(n, spans)}), n), spans
                    )
                    seen.add(tuple(spans))

            # Enumerate every flat segmentation independently of any tag alphabet.
            def flat(i, n=n):
                if i == n:
                    yield ()
                    return
                yield from flat(i + 1)
                for j in range(i + 1, n + 1):
                    for rest in flat(j):
                        yield ((i, j),) + rest

            self.assertEqual(seen, set(flat(0)))

    def test_root_string_contract(self):
        self.assertEqual(decode_string('"1 B 2 I 3 B"', 3), [(0, 2), (2, 3)])
        for raw in ['{"tags":"1 B"}', '"1 X"', '"1 B 2 B"', '"1 B" "1 B"', "null"]:
            with self.assertRaises(ValueError):
                decode_string(raw, 1)
        with TemporaryDirectory() as tmp:
            p = {
                "mode": "fixture",
                "routes": {"x": {"model": "m", "tag": "fixture"}},
                "settings": {"seed": 42},
            }
            journal = SequenceJournal(Path(tmp), p, "x", None)
            v = {"id": "x", "tokens": ["ab", "c"]}
            answer = journal.tag({"uid": "synthetic"}, render(v), 2, raw=True)
            item = json.loads(
                (journal.root / "events/x" / (answer["event"] + ".json")).read_bytes()
            )
            self.assertEqual(
                item["body"]["response_format"]["json_schema"]["schema"],
                {"type": "string", "pattern": pattern(2)},
            )
            self.assertNotIn("tags", item["body"]["messages"][0]["content"])
            self.assertEqual(answer["output"], [])

    def test_invalid_never_repaired(self):
        for raw in (
            "{}",
            '{"tags":1}',
            '{"tags":"1 I 2 O"}',
            '{"tags":"1 B 1 O"}',
            '{"tags":"1 O 2 X"}',
            '{"tags":"1 B"}',
            '{"tags":"1 B 2 O 3 B"}',
            '{"tags":"1 O 2 O","tags":"1 B 2 B"}',
            '{"tags":"1 B 2 I"}remainder',
        ):
            with self.assertRaises(ValueError):
                decode(raw, 2)
        with self.assertRaises(ValueError):
            encode(3, [(0, 2), (1, 3)])

    def test_exact_positions_at_scale(self):
        for n in (1, 2, 244, 1001):
            seq = encode(n, [(i, i + 1) for i in range(n)])
            self.assertEqual(len(decode(json.dumps({"tags": seq}), n)), n)
            self.assertIsNone(re.fullmatch(pattern(n), seq + " "))
        self.assertEqual(decode('{"tags":"1 O 2 I 3 I 4 B"}', 4), [(1, 3), (3, 4)])

    def test_hints_are_additional_information_only(self):
        view = {"id": "dummy", "tokens": ["w"] * 11}
        hints = [[i, j] for i in range(11) for j in range(i + 1, 12)]
        real = render(view, hints=hints)
        hidden = render(view, hints=hints, masked=True)
        self.assertEqual(real[0], hidden[0])
        self.assertEqual(
            re.sub(r"\d", "0", real[1]["content"].splitlines()[-1]),
            hidden[1]["content"].splitlines()[-1],
        )
        self.assertEqual(hidden[1]["content"].count("00-00"), len(hints))
        route = {"tag": "local", "model": "mock"}
        self.assertEqual(
            tag_body(route, real, 11, 42)["response_format"],
            tag_body(route, hidden, 11, 42)["response_format"],
        )
        with self.assertRaises(ValueError):
            render({**view, "terms": []})

    def test_bad_generation_blocks_replay_instead_of_becoming_empty(self):
        with TemporaryDirectory() as tmp:
            p = {
                "mode": "fixture",
                "routes": {"x": {"model": "m", "tag": "fixture"}},
                "settings": {"seed": 42},
            }
            args = (Path(tmp), p, "x", None)
            bad = {"model": "m", "finish_reason": "stop", "raw": '{"tags":"1 B"}'}
            with patch("experiments.tagged.wire.exchange", return_value=bad) as send:
                for _ in range(2):
                    with self.assertRaises(ValueError):
                        Journal(*args).tag({"uid": "q"}, [], 2, raw=True)
                self.assertEqual(send.call_count, 1)
            with self.assertRaises(ValueError):
                Journal(*args, readonly=True).tag({"uid": "other"}, [], 2, raw=True)
