"""Pin MCL-WiC. No gold file is exported by the preparation command."""
from hashlib import sha256
import json
from pathlib import Path
import zipfile

ROOT = Path("runs/term-team/p13-critic")
PUBLIC = ROOT/"nouns.json"
ARCHIVE = ROOT/"all.zip"
ORIGIN = ("https://raw.githubusercontent.com/SapienzaNLP/mcl-wic/"
          "30d05d85a9902081bec8ca2eb2ba552e7570b1e7/SemEval-2021_MCL-WiC_all-datasets.zip")
SHA = "595008e12a88c701850ddd0ca1e42d2a3385d51a6bac451f358f2d770b0ce6e0"
KEY = "MCL-WiC/dev/multilingual/dev.ru-ru."


def source(suffix):
    if sha256(ARCHIVE.read_bytes()).hexdigest()!=SHA:
        raise ValueError("MCL-WiC archive mismatch")
    with zipfile.ZipFile(ARCHIVE) as z:
        return json.loads(z.read(KEY+suffix))


def marked(sentence,a,b):
    if not 0<=a<b<=len(sentence) or not sentence[a:b].strip():
        raise ValueError("Invalid span")
    return sentence[:a]+"⟦"+sentence[a:b]+"⟧"+sentence[b:]


def public():
    out = []
    for r in source("data"):
        if r["pos"]=="NOUN":
            x,y = (marked(r["sentence"+i],int(r["start"+i]),int(r["end"+i])) for i in ("1","2"))
            out.append(dict(id=r["id"],lemma=r["lemma"],first=x,second=y))
    if len({r["id"] for r in out})!=len(out) or len(out)!=572 or len({r["lemma"] for r in out})!=286:
        raise ValueError("Unexpected MCL-WiC nouns")
    return out


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    if not ARCHIVE.exists():
        from urllib.request import urlopen
        raw = urlopen(ORIGIN,timeout=60).read()
        if sha256(raw).hexdigest()!=SHA:
            raise ValueError("Unexpected download")
        with ARCHIVE.open("xb") as f:
            f.write(raw)
    raw = json.dumps(public(),sort_keys=True,ensure_ascii=False).encode()
    if PUBLIC.exists():
        if PUBLIC.read_bytes()!=raw:
            raise ValueError("Existing data differs")
    else:
        with PUBLIC.open("xb") as f:
            f.write(raw)
    print(sha256(raw).hexdigest(),len(raw))
