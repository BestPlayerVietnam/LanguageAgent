import json
from unittest import TestCase
from experiments.coref import Document
from experiments.selective_coref import resolve


class Tests(TestCase):
    def verify(self,a,b,c):
        seen=[]
        def call(name,body):
            seen.append(name)
            r={'answer':dict(direct=a,independent=b,parallel=c)[name]}
            if name=='independent':
                r.update(support='s',challenge='c')
            return dict(raw=json.dumps(r),finish='stop')
        reply=resolve(Document('A B C',((0,1),(2,3),(4,5))).view(3),call)
        return reply,len(seen)

    def test_agreement_skips_call(self):
        self.assertEqual(self.verify(0,0,2),((0,'accept',''),2))
        self.assertEqual(self.verify(1,1,2),((1,'accept',''),2))

    def test_disagree(self):
        self.assertEqual(self.verify(0,2,1),((1,'adjudicate',''),3))

    def test_never_fix(self):
        self.assertEqual(self.verify(1,1.0,1),((None,'fail','review_schema'),2))
        self.assertEqual(self.verify(0,2,3),((None,'adjudicate','range'),3))
