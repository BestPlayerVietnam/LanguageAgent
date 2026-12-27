"""Materialize new questions and a strictly local answer key. Reuse P16's frozen index."""
from pathlib import Path
import gzip
import json
import subprocess as sp
from experiments.active_reading import russian_data as ru
from experiments.term_v6 import bank as b

ROOT = ru.DEST.parent/"p17-memory"
QUESTIONS = ROOT/"questions.json"
KEY = ROOT/"local-key.json"
INDEX_SHA = "ce9d781c13003c7b4b9029d5fc134239c2609c1eb532d59b52f9504d5ac551e4"


def index():
    if b.sha(ru.INPUT)!=INDEX_SHA:
        raise ValueError("P16 index changed")
    return json.loads(gzip.decompress(ru.INPUT.read_bytes()))


def separate(records,public,pilot):
    pool = public["pool"]
    lookup = {s:i for i,s in enumerate(pool)}
    seen = {i for x in pilot.values() for i in x["pair"]}
    qs,key = [],{}
    for r in records:
        x = r["inputs"]
        pair = [lookup[x[k]] for k in ("support_text","text")]
        if seen.intersection(pair):
            continue
        uid = ru.rank("question/"+x["question"])
        if uid in pilot or uid in key or len(set(pair))!=2:
            raise ValueError("Leaked or duplicated question")
        qs.append(dict(id=uid,question=x["question"]))
        key[uid] = dict(answer=r["outputs"],bridge=r["meta"]["bridge_answers"],pair=pair)
    return sorted(qs,key=lambda x:ru.rank("memory-42/"+x["id"])),key


def build():
    records = ru.acquire()
    raw = "".join(json.dumps(r,ensure_ascii=False)+"\r\n" for r in records).encode()
    if sp.check_output(["git","hash-object","--stdin"],input=raw).decode().strip()!="5266c4818d16b11e1c9e64e72a6ab0e97a154cca":
        raise ValueError("Unexpected MultiQ source")
    public,pilot = ru.prepare(records)
    old = index()
    if any(v!=old[k] for k,v in public.items()) or pilot!=b.read(ru.KEY):
        raise ValueError("Unexpected pilot")
    qs,key = separate(records,public,pilot)
    if len(qs)!=725 or any(not v["answer"] or not v["bridge"] for v in key.values()):
        raise ValueError("Unexpected holdout")
    return qs,key


if __name__=="__main__":
    questions,key = build()
    for path,obj in ((QUESTIONS,questions),(KEY,key)):
        b.save(path,obj)
        print(path,len(obj),b.sha(path))
