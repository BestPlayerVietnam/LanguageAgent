import json
from unittest import TestCase
from experiments.coref import Document
from experiments.coref_feedback import trial as reference
from experiments.routing_run import trial
from experiments.feedback_routing import action


class RouteTest(TestCase):
    def test_decision(self):
        self.assertEqual(action(None,0),"fail")
        self.assertEqual(action(0,0),"accept")
        self.assertEqual(action(0,1),"adjudicate")
        self.assertEqual(action(2,1),"adjudicate")

    def test_matches_initial_policy(self):
        view=Document("A B C",((0,1),(2,3),(4,5))).view(3)
        calls={}
        def call(step,body):
            calls[step]=body
            r={'answer':1}
            if 'review' in step or step=='independent':
                r.update(support='A',challenge='B',answer=0)
            return dict(finish='stop',raw=json.dumps(r))
        reference(view,call,['parallel','interactive'])
        trial(view,call)
        for x,y in (('direct','draft'),('independent','parallel_review'),('parallel','parallel_revise')):
            self.assertEqual(calls[x],calls[y])
