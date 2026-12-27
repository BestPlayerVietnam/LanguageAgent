"""Synthetic tests of engine configuration and selection, without NPU inference."""
import unittest
from experiments import ascend_extension as e
from experiments.ascend_boundaries import ENGINE


class EngineTest(unittest.TestCase):
    def record(self, mode, seconds, token='same'):
        return dict(model=e.EXTRA[1], profile=mode, weights='manifest', packages={}, code={},
                    runtime=dict(graph='NONE' if mode=='eager' else 'FULL_DECODE_ONLY',
                                 draft_tokens=3 if mode=='mtp' else 0),
                    probe_sha='fixture',stable=True,seconds=seconds,trials=[dict(signature=token)])

    def test_select_only_faster_matching_and_active_engine(self):
        ref=self.record('eager',10)
        graph=self.record('graph',8)
        mtp=self.record('mtp',4,'different')
        records={'eager':ref,'graph':graph,'mtp':mtp}
        self.assertEqual(e.choose(records),'graph')
        graph['runtime']['graph']='NONE'
        self.assertEqual(e.choose(records),'eager')
        records['mtp']=self.record('mtp',4)
        self.assertEqual(e.choose(records),'mtp')
        ref['stable']=False
        self.assertEqual(e.choose(records),'eager')
        ref['stable']=True
        records['mtp']['runtime']['draft_tokens']=0
        self.assertEqual(e.choose(records),'eager')
        records['mtp']['weights']='other'
        with self.assertRaises(AssertionError):
            e.choose(records)

    def test_preserve_baseline_and_disallow_unavailable_profiles(self):
        for name,tp in zip(e.EXTRA,(1,2)):
            for mode in ('eager','graph'):
                spec=e.config(name,mode,tp)
                self.assertEqual(spec['max_model_len'], ENGINE['max_model_len'])
                self.assertEqual(spec['tensor_parallel_size'],tp)
                self.assertEqual(spec['enforce_eager'],mode=='eager')
        self.assertNotIn('compilation_config',ENGINE)
        self.assertNotIn('speculative_config',ENGINE)
        with self.assertRaises(ValueError):
            e.config(e.EXTRA[0],'mtp',1)
        with self.assertRaises(ValueError):
            e.config(e.EXTRA[1],'eager',1)
        with self.assertRaises(ValueError):
            e.parse_devices('2,2')
        self.assertEqual(len(e.synthetic()),12)
