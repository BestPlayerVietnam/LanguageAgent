"""Document-local corpus experiments. No task labels or target split inside the tool."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZipFile

ROOT = Path("runs/term-team/p12-screen/reference")
URL = ("https://raw.githubusercontent.com/iis-research-team/ruserrc-dataset/"
       "dc70a3d2080ae3021805caf08ee2c38fe5bcd6d5/data_raw/")
FILES = {
    "cloudofscience":"6aac536b08a4d4aa15e5e5ec2ffb6e975daade02a51d514cca6a9d1d008ca4de",
    "itmag":"5577332d873760d9fe3f9796b38aeb6ebfa2ec175ec25d1649279a6b4fcfa094",
    "ius":"c4c43f62a95d590488a308bae5f9c33df89d0fc7ad7ca2c79971cf7e553949ae",
}


def tokenize(text):
    return tuple(re.findall(r"\w+|[^\w\s]",text.casefold()))


def read(name,fetch=False):
    expected = FILES[name]
    file = ROOT/(name+".zip")
    if fetch and not file.exists():
        from urllib.request import urlopen
        with urlopen(URL+file.name,timeout=60) as response:
            data = response.read()
        if sha256(data).hexdigest()!=expected:
            raise ValueError("Reference download mismatch")
        ROOT.mkdir(exist_ok=True,parents=True)
        with file.open("xb") as f:
            f.write(data)
    if sha256(file.read_bytes()).hexdigest()!=expected:
        raise ValueError("Reference hash changed")
    with ZipFile(file) as z:
        return tuple(tokenize(z.read(f).decode("utf-8-sig"))
                     for f in z.infolist() if f.filename.endswith(".txt"))


class Corpus:
    def __init__(self,documents):
        self.documents = tuple(documents)
        self.index = defaultdict(list)
        for d,t in enumerate(self.documents):
            for i,word in enumerate(t):
                self.index[word].append((d,i))

    def locate(self,phrase):
        if not phrase:
            raise ValueError("Empty search term")
        return frozenset((d,i) for d,i in self.index.get(phrase[0],())
                         if self.documents[d][i:i+len(phrase)]==phrase)


@dataclass(frozen=True)
class Claim:
    inner: tuple
    envelopes: tuple


@dataclass(frozen=True)
class Evidence:
    occurrences: int
    covered: int
    residual: int
    residual_documents: int
    # Residual occurrences broken down by the other expansions in the document.
    remaining: tuple


class Challenge:
    """H0 for a lexical query: every use occupies the specified slot in some envelope."""
    def __init__(self,corpus,words,spans):
        self.spans = frozenset(spans)
        if any(not (0<=i<j<=len(words)) for i,j in self.spans):
            raise ValueError("Span outside current document")
        units = [tokenize(w) for w in words]
        offsets = [0]
        for u in units:
            offsets.append(offsets[-1]+len(u))
        seq = sum(units,())
        self.hits = {s:corpus.locate(seq[offsets[s[0]]:offsets[s[1]]]) for s in self.spans}
        self.slots = {}
        for short in sorted(self.spans):
            contained = {}
            for long in sorted(self.spans):
                if long==short or not (long[0]<=short[0] and short[1]<=long[1]):
                    continue
                delta = offsets[short[0]]-offsets[long[0]]
                z = frozenset((d,j+delta) for d,j in self.hits[long])
                if not z<=self.hits[short]:
                    raise ValueError("Slot misalignment")
                contained[long] = z
            if contained:
                self.slots[short] = contained

    def menu(self):
        return tuple((s,tuple(self.slots[s])) for s in self.slots)

    def test(self,claim):
        short,selected = claim.inner,claim.envelopes
        if (short not in self.slots or not selected or tuple(sorted(set(selected)))!=selected
                or not set(selected)<=self.slots[short].keys()):
            raise ValueError("Not a nested hypothesis from this component")
        possible = self.slots[short]
        hits = self.hits[short]
        covered = frozenset().union(*(possible[x] for x in selected))
        residual = hits-covered
        follow = tuple((x,len(residual&cases)) for x,cases in possible.items() if x not in selected)
        return Evidence(len(hits),len(covered),len(residual),len({d for d,_ in residual}),follow)


def dialogue(tool,planner,*,immediate):
    """Two executed programs, same final evidence. Only observation time differs."""
    menu = tool.menu()
    if not menu:
        return ()
    first = planner(menu,())
    result = tool.test(first)
    second = planner(menu,((first,result if immediate else None),))
    return ((first,result),(second,tool.test(second)))


def scan(tool):
    """No decision rule. Enumerate every reachable single-envelope experiment."""
    return {(s,l):tool.test(Claim(s,(l,))) for s,options in tool.menu() for l in options}


def inspect(name,corpus,paired):
    views,data,_,rows,folds,gold = paired(name,"train")
    out = Counter()
    classes = Counter()
    for v,(doc,_),r,g in zip(views,data,rows,gold,strict=True):
        if v["id"]!=r["id"] or doc.uid!=r["id"]:
            raise ValueError("Changed inputs")
        predicted = set(map(tuple,r["pred"]["semantic/f1"]))
        for group in doc.groups:
            tool = Challenge(corpus,v["tokens"],(u.span for u in group))
            obs = scan(tool)
            statuses = {(bool(x.covered),bool(x.residual)) for x in obs.values()}
            classes.update(f"{int(bool(x.covered))}{int(bool(x.residual))}" for x in obs.values())
            out.update(groups=1,nested=int(bool(obs)),multiple=int(len(obs)>1),
                       distinct=int(len(statuses)>1),both=int((True,True) in statuses))
            # The next counters are retrospective only. The tool above has no access to g.
            err = bool((g^predicted)&tool.spans)
            out.update(errors=int(err),distinct_errors=int(err and len(statuses)>1))
        for field,items in (("tp",predicted&g),("fn",g-predicted),("fp",predicted-g)):
            out[field] += len(items)
            out[field+"_hits"] += sum(bool(corpus.locate(tokenize(" ".join(v["tokens"][i:j]))))
                                     for i,j in items)
    return dict(panels=out,pairs=classes)


def main():
    import argparse
    from experiments.term_v6_precheck import a,b,MODELS
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    args = parser.parse_args()
    views,_ = b.v2.get_inputs()
    raw = [tokenize(" ".join(v["tokens"])) for v in views]
    if len(raw)!=79:
        raise ValueError("Only train is allowed")
    overlap = {}
    for name in FILES:
        texts = read(name,args.fetch)
        index = Corpus(texts)
        overlap[name] = dict(documents=len(texts),identical=len(set(texts)&set(raw)),
            shared_run={str(n):sum(any(index.locate(doc[i:i+n]) for i in range(len(doc)-n+1))
                                  for doc in raw) for n in (5,10,20)})
    # Source fixed after a train-only provenance check. No automatic corpus selection.
    evidence = Corpus(read("ius"))
    if any(evidence.locate(t) for t in raw):
        raise ValueError("Overlapping reference")
    result = dict(scope="exploratory_train",agent_calls=0,source="ius",hashes=FILES,
                  overlap=overlap,by_model={m:inspect(m,evidence,a.source.paired) for m in MODELS})
    b.save(ROOT.parent/"coverage.json",result)
    print(overlap)
    print(result["by_model"])


if __name__=="__main__":
    main()
