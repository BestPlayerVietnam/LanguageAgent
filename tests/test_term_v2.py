"""Synthetic fixtures only. Do not interpret outputs as inference."""
import itertools
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.term_v2 import protocol as p, spans, score, run
from experiments.ssda_upstream.types import Evidence, Mention, Span

VIEW = dict(id="fixture", tokens=["Квазитуман", "поглотил", "бирюзовый", "луч", "."])
CACHE = {"fixture": {"spans": [[0, 1], [1, 3], [2, 4], [3, 4]]}}
FORMS = dict.fromkeys(VIEW["tokens"], "NOUN")
SKILLS = {k: (k, "instruction " + k) for k in p.v1.ALL}


def fixture_sources(view, tags=("B O B I O", "O O O B O")):
    out = {}
    for kind, choices in zip(("semantic","linguist"), tags):
        q = p.v1.query(view, "full", kind)
        text = json.dumps({"tags": " ".join(f"{i} {k}" for i,k in enumerate(choices.split(),1))},
                          separators=(",", ":"))
        assert re.fullmatch(q["regex"], text)
        out[p.digest([view["id"], q])] = dict(q, id=view["id"], output=text, finish="stop")
    return out


class Fixture:
    def __init__(self):
        self.raw = {}
        self.fail_judge = False

    def batch(self, uid, specs):
        out = {}
        for ref, q in specs.items():
            stop = "stop"
            if "grammar" in q:
                # The first edge of each grammar skips all proposals.
                answer = " ".join(x.strip() for x in re.findall(r'::= "(\s*\d+ [NO])"', q["grammar"]))
                if self.fail_judge:
                    stop = "length"
            elif "[SB]" in q["regex"]:
                seq = re.findall(r"(\d+) \[SB\]", q["regex"])
                answer = " ".join(f"{i} " + ("S" if int(i)%2 else "B") for i in seq)
            else:
                answer = "Y" if "instruction span_annotation" in q["messages"][0]["content"] else "N"
            text = json.dumps(dict(out=answer), separators=(",", ":"))
            if "regex" in q:
                assert re.fullmatch(q["regex"], text)
            out[ref] = dict(q, id=uid, output=text, finish=stop, batch=0,
                            tokens=5, prompt_tokens=100)
        self.raw.update(out)
        return out


def accepted(panel, fmt):
    ids, edges = spans.decisions(panel, fmt)
    def walk(i, s):
        if i == len(ids):
            seq = " ".join(f"{k} {ch}" for k,ch in zip(ids,s,strict=True))
            yield tuple(spans.decode(panel, fmt, seq))
        else:
            for opts in edges[i]:
                yield from walk(i+len(opts), s+opts)
    return list(walk(0,""))


class TestPanel(unittest.TestCase):
    def test_exact_equivalence_for_all_subsets_of_three_token_intervals(self):
        v = dict(id="demo", tokens=["а","б","а"])
        possible = list(itertools.combinations(range(4),2))
        for mask in itertools.product((0,1), repeat=len(possible)):
            source = [x for x,flag in zip(possible,mask) if flag]
            groups = spans.catalog(v, [], [], source)
            for panel in groups:
                legal = set()
                for bits in itertools.product((0,1), repeat=len(panel)):
                    take = tuple((x.lo,x.hi) for x,flag in zip(panel,bits) if flag)
                    if all(s[1] <= t[0] for s,t in zip(take,take[1:])):
                        legal.add(take)
                for fmt in ("id","bio"):
                    actual = accepted(panel,fmt)
                    self.assertEqual(len(actual),len(legal))
                    self.assertEqual(set(actual),legal)
        self.assertEqual(len(spans.catalog(v, [(0,1)], [(2,3)], [(0,1)])),2)

    def test_authors_verifier_and_merge(self):
        bad = Mention("m1",Span("x",0,1),"TERM",0,[Evidence("y",0,1)])
        self.assertEqual(spans.CHECK.verify_mentions("x",[bad],spans.SCHEMA)[0],[])
        g = spans.catalog(VIEW, [(2,4)], [(2,4)], [(2,4),(2,3),(3,4)])
        self.assertEqual(len(g),1)
        self.assertEqual([x.sources for x in g[0]], ["K","ABK","K"])
        self.assertEqual(g[0][1].conflict,"оба")
        self.assertEqual(g[0][1].quote,"бирюзовый луч")
        with self.assertRaises(ValueError):
            spans.decode(g[0],"id","1 Y 2 Y 3 N")
        with self.assertRaises(ValueError):
            spans.decode(g[0],"bio","3 I 4 O")
        with self.assertRaises(ValueError):
            spans.catalog(dict(VIEW, terms=[]), [], [], [])
        with self.assertRaises(ValueError):
            spans.catalog(VIEW, [], [], [[2,6]])


@patch.object(p.v1, "skills", lambda: SKILLS)
class TestStudy(unittest.TestCase):
    def setUp(self):
        self.engine = Fixture()

    def run_row(self):
        return p.execute(VIEW, CACHE, FORMS, fixture_sources(VIEW).__getitem__, self.engine.batch)

    def test_visible_hidden_and_budget(self):
        row = self.run_row()
        self.assertFalse(row["failed"])
        self.assertEqual(set(row["pred"]),set(p.ARMS))
        self.assertEqual(len(row["refs"]["id_agent"]),len(row["refs"]["id_permuted"]))
        panels = [u for u in row["panels"] if u["pool"]=="pool"]
        hist = lambda name: sorted("".join(u["routes"][name] for u in panels))
        self.assertEqual(hist("id_agent"),hist("id_permuted"))
        self.assertTrue(any(x["sources"]=="K" for u in panels for x in u["items"]))
        for u in panels:
            refs = u["judge"]
            msg = lambda arm: self.engine.raw[refs[arm]]["messages"]
            assert msg("id_agent")[1] == msg("bio_agent")[1]
            for fmt in ("id","bio"):
                show, hide = [msg(fmt+"_"+kind) for kind in ("agent","hidden")]
                self.assertEqual(show[0],hide[0])
                self.assertEqual(re.sub(r" [YN]$", " ?", show[1]["content"], flags=re.M),hide[1]["content"])
                self.assertEqual(u["routes"][fmt+"_hidden"],u["routes"][fmt+"_agent"])
            for c in u["checks"].values():
                for kind in ("S","B"):
                    text = self.engine.raw[c[kind]]["messages"][1]["content"]
                    self.assertNotIn("черновик",text)
                self.assertIn("черновик",self.engine.raw[c["exposed"]]["messages"][1]["content"])

    def test_missing_data_fail_closed(self):
        self.engine.fail_judge = True
        row = self.run_row()
        self.assertEqual(set(row["failed"]),set(p.ARMS))
        self.assertEqual(row["pred"],{})
        with self.assertRaises(ValueError):
            p.execute(VIEW,CACHE,FORMS,fixture_sources(VIEW).__getitem__,lambda u,q:{})
        corrupt = fixture_sources(VIEW)
        next(iter(corrupt.values()))["id"] = "elsewhere"
        with self.assertRaises(ValueError):
            p.execute(VIEW,CACHE,FORMS,corrupt.__getitem__,self.engine.batch)

    def test_exact_replay_and_statistical_contrasts(self):
        row = self.run_row()
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            run.save(base/"0000.json.gz",self.engine.raw)
            ledger = run.Ledger(base)
            replay = p.execute(VIEW,CACHE,FORMS,fixture_sources(VIEW).__getitem__,ledger.batch)
            self.assertEqual(row,replay)
            self.assertEqual(ledger.used,set(self.engine.raw))
            ledger.records.pop(next(iter(ledger.records)))
            with self.assertRaises(ValueError):
                p.execute(VIEW,CACHE,FORMS,fixture_sources(VIEW).__getitem__,ledger.batch)
        pred = row["pred"]
        for a in score.OLD:
            pred["v1_"+a]=[]
        pred["id_agent"]=[[0,1]]
        counts = {"pool": {(0,1)}, "no_klan":set()}
        runs = {name: ([(pred,{},counts)], {}) for name in score.MODELS5}
        with patch.object(score,"bootstrap",lambda n: score.np.ones((100,1), dtype=int)):
            result = score.evaluate(runs, [dict(terms=[[0,1]])])
        self.assertEqual(result["small"]["message"]["delta"],100.)
        self.assertEqual(result["small"]["interaction"]["delta"],100.)
        self.assertEqual(result["small"]["format"]["delta"],0.)
        self.assertEqual(result["small"]["routing"]["family"],3)
        self.assertEqual(result["models"][score.LARGE]["coverage"]["pool"]["recall"],100.)


    def test_worker_and_auditor_share_one_trace(self):
        import types
        import sys
        class Answer:
            def __init__(self, **options):
                self.__dict__.update(options)
        class Engine:
            def chat(engine, messages, sampling_params, **kwargs):
                outputs = []
                for i,(query,opts) in enumerate(zip(messages,sampling_params,strict=True)):
                    q = dict(messages=query, **vars(opts.structured_outputs))
                    rec = self.engine.batch(VIEW["id"], {i:q})[i]
                    outputs.append(Answer(prompt_token_ids=[1], outputs=[
                        Answer(text=rec["output"],finish_reason=rec["finish"],token_ids=[2])]))
                return outputs
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            name = score.MODELS5[0]
            series, parent = base/"p05",base/"p04"
            raw = fixture_sources(VIEW)
            for ref,item in raw.items():
                run.save(parent/name/"raw"/(ref+".json"),dict(item,prompt_tokens=2,tokens=2))
            run.save(parent/name/"rows"/"000.json",dict(id=VIEW["id"], refs={"full":list(raw)},
                     pred={a:[] for a in score.OLD}))
            spec = dict(manifest="test",packages={})
            run.save(series/name/"launch.json",spec)
            run.save(series/name/"protocol.json",dict(spec,runtime={}))
            injected = {"vllm": Answer(SamplingParams=Answer),
                        "vllm.sampling_params": Answer(StructuredOutputsParams=Answer)}
            with patch.dict(sys.modules,injected),patch.multiple(run,SERIES=series,PARENT=parent), \
                    patch.multiple(score,SERIES=series,PARENT=parent),patch.object(score,"checked"):
                row,_=run.run_one(name,0,VIEW,CACHE,FORMS,Engine())
                self.assertEqual(row["failed"],{})
                run.save(series/name/"complete.json",dict(n=1,calls=row["calls"],errors=0))
                resumed,_=run.run_one(name,0,VIEW,CACHE,FORMS,object())
                self.assertEqual(resumed,row)
                rows,usage=score.audit(name,[VIEW],CACHE,FORMS)
                self.assertEqual(usage["actual"]["calls"],row["calls"])
                self.assertEqual(len(rows[0][0]),len(p.ARMS)+len(score.OLD))
                results = score.evaluate({m:(rows,usage) for m in score.MODELS5},[{"terms":[[0,1]]}])
                run.save(series/"scores.json",results)
                self.assertEqual(run.read(series/"scores.json")["documents"],1)
                f=series/name/"rows"/"000.json"
                corrupted=run.read(f)
                corrupted["panels"][0]["routes"]["id_agent"]="X"
                f.write_text(json.dumps(corrupted))
                with self.assertRaises(ValueError):
                    score.audit(name,[VIEW],CACHE,FORMS)


class QueueTest(unittest.TestCase):
    def test_wait_for_every_model_and_parent_audit(self):
        from experiments.term_v2 import queue
        with tempfile.TemporaryDirectory() as d, patch.object(queue,"LOG",Path(d)), \
                patch.object(queue,"PARENT",Path(d)), patch.object(queue,"check_parent") as check:
            root = Path(d)
            for k in queue.NAMES.values():
                (root/f"p04-long-{k}.exit").write_text("0")
            self.assertFalse(queue.parent_ready())
            (root/"p04-long-score.exit").write_text("0")
            self.assertFalse(queue.parent_ready())
            (root/"scores.json").write_text("{}")
            self.assertTrue(queue.parent_ready())
            self.assertEqual(check.call_count,5)
            (root/"p04-long-9.exit").write_text("1")
            with self.assertRaises(RuntimeError):
                queue.parent_ready()

    def test_schedule_without_inference(self):
        from experiments.term_v2 import queue
        import os
        if os.name!="posix":
            self.skipTest("Linux queue")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            devices=dict(zip(queue.MODELS5, ([7],[10],[12],[0],[8,14])))
            started=[]
            class Process:
                def __init__(self,cmd,**kwargs):
                    self.pid=21
                    started.append(cmd[-2])
                    self.name=cmd[-2]
                def poll(self):
                    run.save(root/self.name/"complete.json",dict(n=79))
                    return 0
            with patch.multiple(queue,LOG=root,STATE=root/"state.json",SERIES=root), \
                    patch.object(queue,"parent_ready",side_effect=[False,True]), \
                    patch.object(queue,"network",return_value={}), \
                    patch.object(queue,"devices",return_value=devices), \
                    patch.object(queue,"free_cards",side_effect=[{3,5,6,0,4},{4,7}]), \
                    patch.object(queue.time,"sleep"),patch.object(queue.sp,"Popen",Process), \
                    patch.object(queue.sp,"run") as score_job:
                queue.run(False)
                self.assertEqual(started,list(queue.MODELS5))
                self.assertEqual(run.read(root/"state.json")["phase"],"complete")
                self.assertEqual(score_job.call_count,1)
                self.assertEqual(score_job.call_args.args[0][-1],"experiments.term_v2.score")


if __name__ == "__main__":
    unittest.main()
