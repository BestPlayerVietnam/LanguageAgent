"""Synthetic structural tests only, no inference or claims of model quality."""
import json
import unittest

from experiments.proof_audit import gum_reverse, normalized
from experiments.proof_data import gum_doc
from experiments.coref_proof import normalize_text, trial
from experiments.coref import Document
from experiments.proof_recompute import breakdown


class CheckEvidence(unittest.TestCase):
    def test_nested_groups_and_wiki(self):
        sample='0\tx\t(foo-12-X(bar-3)\n1\ty\tfoo-12)\n2\tz\t(foo-12-X)\n'.encode()
        d,c=gum_doc(sample)
        text,spans,_=gum_reverse(sample)
        self.assertEqual(text,d.text)
        self.assertEqual(spans,[(i,j,k) for (i,j),k in zip(d.spans,c)])

    def test_normalizers(self):
        for s in ['A, b!', 'Ж “Р”   x', 'a\\tb.', 'α β – z', 'a’b']:
            self.assertEqual(normalized(s),normalize_text(s))

    def test_actual_three_step_execution(self):
        d=Document('A BB C',((0,1),(2,4),(5,6)))
        steps=[]
        def provide(step,request):
            steps.append(step)
            content={'answer':1}
            if step=='review':
                content.update(quote='BB',support='a',challenge='b')
            return dict(finish='stop',raw=json.dumps(content))
        result=trial(d.view(3),provide,order=('verified',))
        self.assertEqual(steps,['direct','review','verified'])
        self.assertTrue(result['found'])
        self.assertEqual(result['rows']['verified']['answer'],1)
        steps.clear()
        full=trial(d.view(3),provide)
        self.assertEqual(full['rows']['verified'],result['rows']['verified'])

    def test_vote_split_multiple_correct(self):
        r={}
        for name,address,correct in [('direct',1,1),('review',2,1),('blind',0,0),('quote',0,0),('verified',1,1),('vote',[1,2,0],2/3)]:
            r[name]=dict(new='0',answer=json.dumps(address),correct=str(correct),found='True',error='')
        v=breakdown([r])
        self.assertEqual(v['split']['two_or_more'],1)
        self.assertEqual(v['all']['gains'],1)
        self.assertEqual(v['all']['losses'],0)
        self.assertEqual(v['all']['vote'],2/3)
