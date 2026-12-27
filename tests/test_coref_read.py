import unittest
from experiments.coref import ARMS, Document, decode, split_document, sample, trajectory


class CorefReadTest(unittest.TestCase):
    def test_utf16_and_hidden_groups(self):
        a={"text":"𐐀 Два. Три", "entities":[[[0,2],[3,6]],[[8,11]]]}
        b=dict(a,entities=[[[8,11],[3,6]],[[0,2]]])
        doc, groups=split_document(a)
        doc2, groups2=split_document(b)
        self.assertNotEqual(groups,groups2)
        self.assertEqual(doc.view(3),doc2.view(3))
        self.assertIn("2 Два",doc.view(3).given())
        self.assertIn("⟦ЦЕЛЬ⟧Три",doc.view(3).given())

    def test_no_repair(self):
        for raw in ('{"answer":true}','{"answer":1,"answer":0}','{"answer":-1}','{"answer":3}','{"answer":"2"}',''):
            self.assertIsNotNone(decode({"raw":raw,"finish":"stop"},"answer",2)[1])
        self.assertEqual(decode({"raw":'{"answer":0}',"finish":"stop"},"answer",2)[1],None)

    def test_split(self):
        s=sample("x",80)
        self.assertEqual(len(set(s["main"]+s["pilot"]+[1])),34)

    def test_mask_and_reader_replay(self):
        calls={}
        def fake(step,kind,msgs):
            calls[step]=msgs
            data={"first":'{"retrieval_query":1}',"plain":'{"retrieval_query":2}',
                  "gap":'{"evidence":"F","gaps":"UNKNOWN","retrieval_query":2}',
                  "answer":'{"answer":1}'}
            return {"finish":"stop","raw":data[kind]}
        doc=Document("X. MARK"+" "*800+"Y T",((0,1),(807,808),(809,810)))
        result=trajectory(doc.view(3),fake)
        self.assertEqual(tuple(result),ARMS)
        self.assertEqual(len(calls),7)
        self.assertNotIn("MARK",str(calls["delayed_select"]))
        self.assertIn("MARK",str(calls["adaptive_select"]))
        self.assertIn("MARK",str(calls["delayed_final"]))
        self.assertNotIn("UNKNOWN",str(calls["delayed_final"]))
        self.assertEqual(result["adaptive"]["final"],result["plain"]["final"])
        self.assertEqual(calls["adaptive_select"][0],calls["delayed_select"][0])

    def test_failure_propagation(self):
        view=Document("A B",((0,1),(2,3))).view(2)
        out=trajectory(view,lambda *args:{"finish":"stop","raw":'{"answer":0}'})
        self.assertEqual(out["adaptive"]["error"],"first_schema")
        self.assertIsNone(out["adaptive"]["answer"])
