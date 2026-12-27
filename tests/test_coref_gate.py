import json
from unittest import TestCase
from experiments.coref import Document
from experiments.coref_gate import trial, binary


class GateTest(TestCase):
    def run_case(self,candidate):
        calls={}
        def step(name,body):
            calls[name]=body["messages"]
            reply={"direct":{"answer":0},"rank":{"answer":candidate},
                   "blind":{"linked":False},"linked":{"linked":True}}[name]
            return dict(finish="stop",raw=json.dumps(reply))
        doc=Document("A B C",((0,1),(2,3),(4,5)))
        return trial(doc.view(3),step,["linked","blind"])["rows"],calls

    def test_channel(self):
        rows,calls=self.run_case(2)
        self.assertEqual(rows["blind"]["answer"],0)
        self.assertEqual(rows["linked"]["answer"],2)
        self.assertEqual(calls["blind"][0],calls["linked"][0])
        self.assertEqual(calls["blind"][1]["content"][:-5],calls["linked"][1]["content"][:-1])

    def test_no_repair(self):
        for c in (0,3,"1",True):
            rows,calls=self.run_case(c)
            self.assertEqual(len(calls),2)
            for k in ("blind","linked"):
                self.assertIsNone(rows[k]["answer"])
                self.assertTrue(rows[k]["error"])

    def test_boolean_strictness(self):
        for raw in ('{"linked":0}','{"linked":"false"}','{"linked":true,"linked":true}'):
            self.assertEqual(binary(dict(finish="stop",raw=raw)),(None,"schema"))
