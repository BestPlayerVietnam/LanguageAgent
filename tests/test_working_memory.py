from unittest import TestCase
from experiments.working_memory import policy as p,data


class Tok:
    def encode(self,s,**unused):
        return list(map(ord,s))

    def apply_chat_template(self,items,**unused):
        return "\n".join(x["content"] for x in items)


class Tape:
    def __init__(self,writer="альфа|Какой цвет?",query="бета"):
        self.record,self.query = writer,query
        self.events = []

    def request(self,name,qs):
        self.events.append(name)
        values = dict(search=self.query,writer=self.record,fixed="1",adaptive="0")
        return [dict(text=values.get(name,f"test{i}"),ids=[5],prompt=q.get("ids",[4]),finish="stop")
                for i,q in enumerate(qs)]

    def finish(self):
        assert self.events[-1]=="reader"


class TestMemory(TestCase):
    def setUp(self):
        self.tok = Tok()
        self.render = p.Renderer(self.tok)
        self.pool = ["альфа серый","бета синий","гамма"]
        self.row = dict(id="fixture",question="альфа")
        self.v = self.render.encode_record("слово|вопрос?")

    def execute(self,tape):
        return p.perform([self.row],self.pool,p.search.Index(self.pool,{}),tape,self.tok)

    def test_interventions(self):
        r = self.render
        a = r.readers("text",self.v,"коротко","черновик")
        self.assertEqual(len(set(len(q["ids"]) for q in a.values())),1)
        full = r.block(self.v,"full")
        flat = r.block(self.v,"unlabelled")
        x,y = self.v
        pos = len(r.labels[0])+len(r.sep)
        pos2 = pos+len(x)+2*len(r.sep)+len(r.labels[1])
        self.assertEqual(full[pos:pos+len(x)],x)
        self.assertEqual(flat[pos:pos+len(x)],x)
        self.assertEqual(full[pos2:pos2+len(y)],y)
        self.assertEqual(flat[pos2:pos2+len(y)],y)
        for label in ("object","goal"):
            q = r.block(self.v,label)
            self.assertEqual(q[pos:pos+len(x)],x if label=="object" else [ord("?")]*len(x))
            self.assertEqual(q[pos2:pos2+len(y)],y if label=="goal" else [ord("?")]*len(y))

    def test_audit_slots(self):
        from experiments.working_memory.audit import inspect_slots
        inspect_slots(self.render,self.v)
        inspect_slots(self.render,None)

    def test_distinct_router_invocations(self):
        from experiments.working_memory.audit import addresses
        usage = {s:dict(logical=int(s in ("fixed","adaptive")))
                 for s in ("search","fixed","direct","notes","writer","adaptive","reader")}
        identical = [{"q":{"ids":[1,2]},"text":v} for v in ("0","1")]
        mapped = addresses(identical,usage)
        self.assertEqual({k[0]:r["text"] for k,r in mapped.items()},{"fixed":"0","adaptive":"1"})
        usage["fixed"]["logical"]=2
        usage["adaptive"]["logical"]=0
        with self.assertRaises(ValueError):
            addresses(identical,usage)

    def test_before(self):
        r = self.render
        self.assertEqual(len(r.before("text")["ids"]),
                         len(r.message("text",r.block(self.v,"full"),True)["ids"]))
        self.assertNotIn("слово","".join(map(chr,r.before("text")["ids"])))

    def test_roles(self):
        t = Tape()
        r = self.execute(t)
        x, = r["predictions"]
        self.assertLess(t.events.index("fixed"),t.events.index("writer"))
        self.assertLess(t.events.index("adaptive"),t.events.index("reader"))
        self.assertEqual(x["answers"]["adaptive"],x["answers"]["object"])
        self.assertEqual(x["answers"]["fixed"],x["answers"]["goal"])
        self.assertEqual(x["second"],1)
        self.assertEqual(set(x["answers"]),set(p.ARMS))
        self.assertTrue(x["usable"])
        self.assertEqual(r["logical_readers"],8)

    def test_invalid_is_not_rewritten(self):
        for text in ("","one","a|b|c"," |x","a\n|x","b|"+"z"*99):
            self.assertIsNone(self.render.encode_record(text))
        x, = self.execute(Tape("xyz"))["predictions"]
        self.assertFalse(x["usable"])
        self.assertEqual(len({x["answers"][a] for a in ("full","object","goal","silent","adaptive")}),1)

    def test_missing_search(self):
        x, = self.execute(Tape(query=""))["predictions"]
        self.assertIsNone(x["second"])
        self.assertFalse(any(x["answers"].values()))

    def test_gold_exclusion(self):
        self.row["answer"] = "reject"
        with self.assertRaises(ValueError):
            self.execute(Tape())

    def test_separation(self):
        def row(q,a,c):
            return dict(inputs=dict(question=q,text=a,support_text=c),outputs="s",meta=dict(bridge_answers="i"))
        records = [row("aa","a","b"),row("ab","c","a"),row("bb","c","d")]
        qs,k = data.separate(records,dict(pool=list("abcd")),{"old":{"pair":[1,0]}})
        self.assertEqual([x["question"] for x in qs],["bb"])
        self.assertEqual(set(qs[0]),{"question","id"})
        self.assertEqual(len(k),1)
