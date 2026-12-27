"""Synthetic tests only. No model or corpus is accessed."""
from itertools import product
import re
import unittest

from experiments import boundaries as b


class ProtocolTest(unittest.TestCase):
    def test_allowed_intervals_are_exactly_the_one_mention_intersections(self):
        for n in range(1, 6):
            for tags in product("BIO", repeat=n):
                draft=b.decode_tags(" ".join(f"{i+1} {t}" for i,t in enumerate(tags)))
                for i,pat in enumerate(b.edit_regex(n,draft)):
                    for l in range(n):
                        for h in range(l+1,n+1):
                            targets=[j for j,(a,z) in enumerate(draft) if l<z and a<h]
                            self.assertEqual(bool(re.fullmatch(pat,f"{i+1}:{l+1}-{h}")),targets==[i])

    def test_common_branches_and_same_count(self):
        v={"id":"a","tokens":["a","b","a","c"]}
        d=[(0,1),(3,4)]
        self.assertEqual(b.choices("1:0 2:1"),[1])
        sets=b.target_sets("a",2,[1])
        self.assertEqual(len(sets["random"]),len(sets["chosen"]))
        tools=b.DocumentTools.from_public(v,d)
        queries=[b.edit_query(v,d,tools.phrase_rows(sets[k],[])) for k in ("review","all","chosen","random")]
        self.assertTrue(all(q==queries[0] for q in queries))
        self.assertEqual(b.decode_edits(v,d,"1:1-1 2:4-4"),d)
        with self.assertRaises(ValueError):
            b.decode_edits(v,d,"1:1-3 2:2-4")

    def test_format_ends_empty_and_adjacent_mentions(self):
        v={"id":"a","tokens":["a","b","c","d"]}
        q=b.tag_query(v)
        raw={"regex":q["regex"],"output":'{"tags":"1 O 2 I 3 B 4 I"}',"finish":"stop"}
        self.assertEqual(b.decode_tags(b.parse(raw,"tags")),[(1,2),(2,4)])
        with self.assertRaises(ValueError):
            b.parse({**raw,"finish":"length"},"tags")
        self.assertEqual(b.decode_tags("1 O 2 O 3 O 4 O"),[])
        self.assertEqual(b.target_sets("a",0,[])["random"],[])
        with self.assertRaises(AssertionError):
            b.tag_query({**v,"terms":[]})
