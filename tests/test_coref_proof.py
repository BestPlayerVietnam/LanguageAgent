from unittest import TestCase
import json
from experiments.coref import Document
from experiments.coref_proof import presence, trial
from experiments.proof_data import gum_doc
from experiments.proof_score import credit


class CorefProofTest(TestCase):
    def test_nested(self):
        doc,c=gum_doc(b'0\tP\t(a-1(b-2-B)\n1\tQ\ta-1)\n2\tR\t(a-1)\n')
        self.assertEqual(c,(2,1,1))
        self.assertEqual(doc.spans,((0,1),(0,3),(4,5)))

    def test_match(self):
        self.assertTrue(presence('A, b','a B'))
        self.assertFalse(presence('A, b','C'))
        self.assertFalse(presence('abc','...'))

    def test_credit(self):
        self.assertEqual(credit([0,1,2],{1,2}),2/3)
        self.assertEqual(credit([1,1,2],{2}),0)
        self.assertEqual(credit([0,0,1],{0}),1)
        self.assertEqual(credit(None,{0}),0)

    def fake(self,quote):
        calls={}
        def call(name,body):
            calls[name]=body
            obj={'answer':1}
            if name=='review':
                obj.update(support='s',challenge='c',quote=quote,answer=0)
            return {'finish':'stop','raw':json.dumps(obj)}
        return trial(Document('A B C',((0,1),(2,3),(4,5))).view(3),call),calls

    def test_control(self):
        result,calls=self.fake('D')
        self.assertFalse(result['found'])
        self.assertEqual(result['rows']['verified']['answer'],1)
        self.assertEqual(len(calls),7)
        judge={k:v['messages'] for k,v in calls.items() if k not in ('review','direct')}
        self.assertEqual(len({x[0]['content'] for x in judge.values()}),1)
        def info(k):return json.loads(judge[k][1]['content'].split('Заключения: ')[1])
        v=info('verified')
        self.assertFalse(v.pop('quote_found'))
        self.assertEqual(v,info('quote'))
        v.pop('quote')
        self.assertEqual(v,info('arguments'))
        self.assertEqual(info('numbers'),{'first':1,'second':0})
        self.assertEqual(info('blind'),{})

    def test_no_correction(self):
        r,_=self.fake('')
        self.assertEqual(r['rows']['vote']['error'],'review_schema')
        self.assertIsNone(r['rows']['verified']['answer'])
        self.assertEqual(r['rows']['blind']['answer'],1)
