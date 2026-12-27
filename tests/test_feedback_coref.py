from unittest import TestCase
import json
from experiments.coref_multi import litbank
from experiments.coref import Document
from experiments.coref_feedback import trial


def case():
    return Document("A B C",((0,1),(2,3),(4,5))).view(3)


class FeedbackTest(TestCase):
    def test_coincident_boundaries(self):
        data='\n'.join('\t'.join(['d','0',str(i),word]+['-']*8+[tag]) for i,(word,tag) in enumerate([('AA','(12|(1)'),('BB','12)'),('CC','(1)')]))
        d,g=litbank(data.encode())
        self.assertEqual(d.spans,((0,2),(0,5),(6,8)))
        self.assertEqual(g,(1,12,1))

    def test_control(self):
        calls={}
        def fake(step,body):
            calls[step]=body["messages"]
            resp={'answer':1}
            if 'review' in step:
                resp.update(support='U',challenge='V')
            return dict(finish='stop',raw=json.dumps(resp))
        result=trial(case(),fake,['parallel','interactive'])
        self.assertEqual(len(calls),4)
        for ms in calls.values():
            self.assertTrue(ms[1]["content"].startswith(case().given(full=True)))
        a,b=calls['interactive_review'],calls['parallel_review']
        self.assertEqual(a[0],b[0])
        self.assertEqual(a[1]['content'].rsplit(' ',1)[0],b[1]['content'].rsplit(' ',1)[0])
        self.assertTrue(a[1]['content'].endswith(': 1'))
        self.assertTrue(b[1]['content'].endswith(': скрыт'))
        self.assertEqual(result['rows']['interactive']['steps'][-1],'parallel_revise')

    def test_invalid_target(self):
        def fake(step,body):
            return dict(finish='stop',raw='{"answer":3}' if step=='draft' else '{"answer":0,"support":"A","challenge":"B"}')
        r=trial(case(),fake,['interactive','parallel'])['rows']
        self.assertEqual(r['direct']['error'],'range')
        self.assertEqual(r['independent']['answer'],0)
        self.assertIsNone(r['interactive']['answer'])
        self.assertIsNone(r['parallel']['answer'])
