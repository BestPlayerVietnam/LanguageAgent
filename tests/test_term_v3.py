"""Exhaustive small-catalog checks and synthetic traces. No inference."""
import itertools
import json
import re
import unittest
from fractions import Fraction

from experiments.term_v3 import branches as b, protocol as p
from experiments.term_v3 import diagnostics as d


def language(ebnf):
    """Interpret the actual generated EBNF independently, without a tokenizer."""
    rules = dict(line.split(" ::= ", 1) for line in ebnf.splitlines())

    def expand(name):
        for option in rules[name].split(" | "):
            s, pos = json.JSONDecoder().raw_decode(option)
            if pos == len(option):
                yield s
            else:
                assert option[pos] == " "
                for tail in expand(option[pos + 1:]):
                    yield s + tail

    for raw in expand("root"):
        yield json.loads(raw)["out"]


def choices(spans):
    for flags in itertools.product((False, True), repeat=len(spans)):
        selected = frozenset(itertools.compress(spans, flags))
        if all(a[1] <= c[0] for a, c in itertools.combinations(sorted(selected), 2)):
            yield selected


def connected(spans):
    # Independent reference: the union has no cut at an interior start.
    return all(any(a < cut < z for a, z in spans)
               for cut in {s[0] for s in spans} - {min(spans)[0]})


def catalogs(n=3):
    spans = list(itertools.combinations(range(n + 1), 2))
    for size in range(1, len(spans) + 1):
        for seq in itertools.combinations(spans, size):
            if connected(seq):
                yield seq


PANEL = b.Panel(((0, 2), (1, 3), (2, 4)), 0)
VIEW = {"id": "artificial", "tokens": ["А", "Б", "В", "Г"]}


def rec(out):
    return {"output": json.dumps({"out": out}, separators=(",", ":")), "finish": "stop"}


class TestTermV3(unittest.TestCase):
    def test_exact_languages_and_marginals(self):
        for spans in catalogs():
            valid = set(choices(spans))
            for j, pivot in enumerate(spans):
                panel = b.Panel(spans, j)
                expected = {mode: set() for mode in b.MODES}
                for x, y in itertools.product(valid, repeat=2):
                    delta = x ^ y
                    expected["free"].add((x, y))
                    if not delta or pivot in delta:
                        expected["anchor"].add((x, y))
                        if not delta or connected(delta):
                            expected["linked"].add((x, y))
                    mix = b.split_effect(panel, x, y)
                    self.assertTrue(set(mix.values()) <= valid)
                    self.assertEqual((mix[0, 0], mix[1, 1]), (x, y))
                    self.assertEqual((mix[1, 0] ^ mix[0, 1]), delta)
                    if (x, y) in expected["linked"]:
                        self.assertEqual(mix[0, 0], mix[0, 1])
                        self.assertEqual(mix[1, 0], mix[1, 1])
                singles = [p._single(panel, a) for a in language(b.single_grammar(panel))]
                self.assertCountEqual(singles, valid)
                for mode in b.MODES:
                    emitted = list(language(b.grammar(panel, mode)))
                    for order in b.ORDERS:
                        pairs = [b.decode(panel, a, mode, order) for a in emitted]
                        self.assertCountEqual([(d["N"], d["Y"]) for d in pairs], expected[mode])
                        for col in order:
                            self.assertEqual({d[col] for d in pairs}, valid)

    def test_minimal_witnesses(self):
        # A and C only touch. B intersects both. A is the question.
        bad = "1 NY 2 NN 3 NY"
        b.decode(PANEL, bad, "anchor", "NY")
        with self.assertRaises(ValueError):
            b.decode(PANEL, bad, "linked", "NY")
        # Changing from B to A+C is one connected substitution.
        b.decode(PANEL, "1 NY 2 YN 3 NY", "linked", "NY")
        # Even the opposite direction and an unchanged answer are legal.
        b.decode(PANEL, "1 YN 2 NY 3 YN", "linked", "NY")
        b.decode(PANEL, "1 NN 2 YY 3 NN", "linked", "NY")
        unrelated = "1 NN 2 NN 3 YN"
        b.decode(PANEL, unrelated, "free", "NY")
        with self.assertRaises(ValueError):
            b.decode(PANEL, unrelated, "anchor", "NY")

    def test_pre_is_sealed_but_post_needs_both_calls(self):
        records = {key: rec("1 N 2 N 3 N" if key[0] == "single" else "1 NN 2 NN 3 NN")
                   for key in p.editors(VIEW, PANEL, "NY")}
        records["linked", "?"] = rec("1 NY 2 NN 3 NN")
        # Under POST both columns can move together after seeing a signal.
        records["linked", "Y"] = rec("1 NN 2 NN 3 YY")
        table = p.freeze(PANEL, records, "NY")
        self.assertEqual(p.apply_observation(table, rec("Y"))["pre_linked"], {(0, 2)})
        self.assertEqual(p.apply_observation(table, rec("N"))["pre_linked"], set())
        self.assertEqual(table["post_linked"].yes, {(2, 4)})
        self.assertEqual(table["post_linked"].no, set())
        with self.assertRaises(ValueError):
            p.apply_observation(table, rec("?"))
        with self.assertRaises(ValueError):
            p.freeze(PANEL, dict(records, extra=rec("Y")), "NY")
        records["free", "?"]["finish"] = "length"
        with self.assertRaises(ValueError):
            p.freeze(PANEL, records, "NY")

    def test_isolation_and_display_order(self):
        self.assertEqual(PANEL, p.plan(PANEL.spans, rec("1")))
        for bad in ("0", "01", "4"):
            with self.assertRaises(ValueError):
                p.plan(PANEL.spans, rec(bad))
        q = p.coordinator(VIEW, PANEL.spans)
        self.assertTrue(re.fullmatch(q["regex"], rec("1")["output"]))
        for fn, arg in ((p.coordinator, PANEL.spans), (p.specialist, PANEL)):
            with self.assertRaises(ValueError):
                fn(dict(VIEW, terms=[]), arg)
        with self.assertRaises(ValueError):
            p.editors(dict(VIEW, terms=[]), PANEL, "NY")
        with self.assertRaises(ValueError):
            p.specialist(VIEW, b.Panel(((2, 5),), 0))
        for order in b.ORDERS:
            requests = p.editors(VIEW, PANEL, order)
            self.assertEqual(len(requests), 12)
            self.assertEqual(len({requests[m, "?"]["grammar"] for m in b.MODES}), 3)
            for mode in b.MODES:
                for bit in "?NY":
                    r = requests[mode, bit]
                    self.assertEqual(r["grammar"], requests[mode, "?"]["grammar"])
                    self.assertEqual(r["messages"], requests["free", bit]["messages"])
                    body = r["messages"][-1]["content"]
                    self.assertEqual(body[:-1], requests[mode, "?"]["messages"][-1]["content"][:-1])
                    self.assertEqual(body[-1], bit)
            parsed = b.decode(PANEL, "1 NY 2 NN 3 NN", "linked", order)
            self.assertEqual(parsed[order[1]], {(0, 2)})
            self.assertEqual(parsed[order[0]], set())

    def test_no_repairs(self):
        for wrong in ("1 NY 2 NY 3 NN", "1 NN 3 NN 2 NN", "1 N 2 NN 3 NN", "1 NN 2 NN"):
            with self.assertRaises(ValueError):
                b.decode(PANEL, wrong, "free", "NY")
        for spans in (((0, 1), (1, 3)), ((0, 1), (0, 1)), ((0, 2), (0, 1)), ()):
            with self.assertRaises(ValueError):
                b.Panel(spans, 0)

    def test_exact_placebo_counts_against_all_permutations(self):
        groups = [b.Panel(((i, i+1),), 0) for i in range(3)]
        outcomes = [p.Response(frozenset(), frozenset(g.spans)) for g in groups]
        gold = {(0, 1), (1, 2), (7, 9)}
        bits = "YYN"
        actual, expected = d.matched_null(groups, outcomes, bits, gold)
        self.assertEqual(actual.f1(), Fraction(4, 5))
        brute = [d.matched_null(groups, outcomes, perm, gold)[0]
                 for perm in itertools.permutations(bits)]
        self.assertEqual(expected.tp, Fraction(sum(c.tp for c in brute), len(brute)))
        self.assertEqual(expected.predicted, 2)
        self.assertEqual(expected.actual, 3)
        self.assertEqual(expected.f1(), Fraction(8, 15))
        same = d.matched_null(groups, outcomes, "YYY", gold)
        self.assertEqual(*same)
        self.assertEqual(d.matched_null([], [], "", gold)[0].actual, 3)

    def test_edit_direction(self):
        resp = p.Response(frozenset(), frozenset({(0, 2), (2, 4)}))
        for bit in "NY":
            diff = d.response_changes(PANEL, resp, bit, {(0, 2)})
            self.assertEqual(diff["correct_observation"], bit == "Y")
            for name in diff["all"]:
                self.assertEqual(diff["all"][name], diff["anchor_component"][name]
                                 + diff["other_components"][name])
        self.assertEqual(diff["anchor_component"]["added_true"], 1)
        self.assertEqual(diff["other_components"]["added_false"], 1)

    def test_uniform_question_keeps_every_pivot_and_every_gold(self):
        alt = {0: {(0, 2)}, 1: {(1, 3)}, 2: set()}
        selected, null = d.uniform_question([PANEL], [alt], {(0, 2), (7, 8)})
        self.assertEqual(selected.f1(), Fraction(2, 3))
        self.assertEqual(null.f1(), Fraction(1, 4))
        with self.assertRaises(ValueError):
            d.uniform_question([PANEL], [{0: set()}], set())
        with self.assertRaises(ValueError):
            d.uniform_question([PANEL], [], set())


if __name__ == "__main__":
    unittest.main()
