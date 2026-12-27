"""The diagnostic grammar has the exact support of nonempty token intervals."""

import json
import re
import unittest
from copy import deepcopy

from experiments.span_grammar import constrained_copy, span_pattern
from languageagent.term_transport import request_body


class SpanGrammar(unittest.TestCase):
    def test_support(self):
        for n in (0, 1, 2, 3, 5, 10, 19, 32, 101):
            grammar = re.compile(span_pattern(n))
            self.assertIsNotNone(grammar.fullmatch("[]"))
            for start in range(-1, n + 2):
                for end in range(-1, n + 2):
                    result = grammar.fullmatch(f"[[{start},{end}]]")
                    self.assertEqual(bool(result), 0 <= start < end <= n)
        for n in (True, -1, 1.5):
            with self.assertRaises(ValueError):
                span_pattern(n)

    def test_lists(self):
        grammar = re.compile(span_pattern(3))
        spans = [[1, 3], [0, 2], [0, 3], [0, 1]] * 50
        self.assertIsNotNone(
            grammar.fullmatch(json.dumps(spans, separators=(",", ":")))
        )
        for bad in ("[[0,1],[3,3]]", "[,[1,2]]", "[[0,2],]", "[[0,12]]", "[[0,03]]"):
            self.assertIsNone(grammar.fullmatch(bad))

    def test_only_pattern_changes(self):
        route = {"model": "synthetic", "tag": "local"}
        body = request_body(route, [], "extract", 42)
        original = deepcopy(body)
        view = {"id": "example", "tokens": ["а", "б"]}
        new = constrained_copy(body, view)
        self.assertEqual(body, original)
        original["response_format"]["json_schema"]["schema"]["properties"]["items"][
            "pattern"
        ] = span_pattern(2)
        self.assertEqual(original, new)
        with self.assertRaises(ValueError):
            constrained_copy(body, {**view, "terms": []})
