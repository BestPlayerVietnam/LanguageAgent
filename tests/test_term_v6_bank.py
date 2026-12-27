from unittest import TestCase
from experiments.term_v6 import bank as b, worker


class BankTests(TestCase):
    def test_strict_positional_grammar(self):
        view = dict(id='fixture',tokens=['А','Б','В'])
        for side in (0,1):
            for i in range(1,4):
                q = b.query(view,side,i)
                def answer(x):
                    return b.parse(q,dict(q,output=x,finish='stop',tokens=3,prompt_tokens=10))[0]
                self.assertEqual(answer('000'),0)
                for j in range(1,4):
                    if (side==0 and i<=j) or (side==1 and i>=j):
                        self.assertEqual(answer(f'{j:03d}'),j)
                    else:
                        with self.assertRaises(ValueError):
                            answer(f'{j:03d}')
                for x in ('00','-1',' 001','004','001\n','0000'):
                    with self.assertRaises(ValueError):
                        answer(x)
                with self.assertRaises(ValueError):
                    b.parse(q,dict(q,output='000',finish='length',tokens=3))
        with self.assertRaises(ValueError):
            b.collect(dict(view,terms=[]),None)

    def test_full_bank(self):
        def synth(uid,req):
            self.assertEqual(len(req),6)
            return {k:dict(q,output='000',finish='stop',tokens=3,prompt_tokens=51) for k,q in req.items()}
        view = dict(id='foo',tokens=['А','Б','В'])
        table = b.collect(view,synth)['table']
        self.assertEqual(table,[[[0,51,3]]*3]*2)
        with self.assertRaises(ValueError):
            b.collect(view,lambda *_:{})

    def test_occupancy(self):
        data = '\n'.join(f'| {i%2} {i} | 0000:99:' for i in range(16))
        data += '\nProcess memory |\n'+'\n'.join(f'| No running processes found in NPU {i} |' for i in range(7))
        data += '\n| 7   0 | 100 | python |'
        self.assertEqual(worker.idle_chips(data),set(range(16))-{14})
        with self.assertRaises(ValueError):
            worker.idle_chips('')
