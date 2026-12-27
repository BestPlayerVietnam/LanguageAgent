"""Build the Russian retrieval pool locally. References never leave this host."""
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import gzip
import json
import re
import urllib.request

SOURCE = Path("runs/term-team/p15-source")
DEST = SOURCE.parent/"p16-multiq"
INPUT = DEST/"public.json.gz"
KEY = DEST/"local-key.json"
URL = ("https://datasets-server.huggingface.co/rows?dataset=MERA-evaluation/MERA"
       "&config=multiq&split=train&offset={}&length=100")


def wordlist(s):
    return re.findall(r"\w+",s.casefold())


def rank(s):
    return sha256(s.encode()).hexdigest()


def acquire():
    SOURCE.mkdir(parents=True,exist_ok=True)
    records = []
    for i in range(0,1056,100):
        p = SOURCE/f"m{i}.json"
        if not p.exists():
            with urllib.request.urlopen(URL.format(i),timeout=90) as res:
                rows = json.load(res)["rows"]
            p.write_text(json.dumps([r["row"] for r in rows],ensure_ascii=False),encoding="utf-8")
        records.extend(json.loads(p.read_bytes()))
    if sorted(r["meta"]["id"] for r in records)!=list(range(1056)):
        raise ValueError("Unexpected rows")
    return records


def prepare(records,n=192):
    pool = sorted({r["inputs"][k] for r in records for k in ("text","support_text")},key=rank)
    idx = {s:i for i,s in enumerate(pool)}
    inputs,key = [],{}
    for r in sorted(records,key=lambda r:rank("read-42/"+str(r["meta"]["id"])))[:n]:
        x = r["inputs"]
        uid = rank("question/"+x["question"])
        inputs.append(dict(id=uid,question=x["question"]))
        key[uid] = dict(pair=[idx[x["support_text"]],idx[x["text"]]],answer=r["outputs"])
    if len(key)!=n or any(len(set(g["pair"]))!=2 for g in key.values()):
        raise ValueError("Check pool")
    return dict(pool=pool,questions=inputs),key


def morph(pub):
    import pymorphy2
    from modules.klan.tools.pymorphy2_cli import morphology
    analyzer = pymorphy2.MorphAnalyzer(lang="ru")
    words = sorted({w for s in pub["pool"]+[q["question"] for q in pub["questions"]]
                    for w in wordlist(s)})
    forms = {}
    for i in range(0,len(words),256):
        out = morphology(words[i:i+256],analyzer)
        for word,readings in out["tokens"].items():
            forms[word] = sorted({p["norm"] for p in readings})
            if not forms[word]:
                raise ValueError("Missing parse")
    return forms


def store(p,obj):
    data = json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
    if p.suffix==".gz":
        data = gzip.compress(data,mtime=0)
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with p.open("xb") as f:
            f.write(data)
    if p.read_bytes()!=data:
        raise ValueError("Cache mismatch")
    print(p,len(data),sha256(data).hexdigest())


if __name__=="__main__":
    pub,key = prepare(acquire())
    pub["forms"] = morph(pub)
    pub["version"] = [version(p) for p in ("pymorphy2","pymorphy2-dicts-ru")]
    print(len(pub["pool"]),len(pub["questions"]),len(pub["forms"]))
    store(INPUT,pub)
    store(KEY,key)
