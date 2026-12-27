"""Post-hoc descriptive audit. Never used by the search policy or primary scorer."""
from collections import Counter
import gzip
import json
import subprocess as sp
from .russian_data import DEST,KEY,INPUT,acquire,prepare,rank,wordlist
from .score_search import b,ARMS


def contains(text,answer):
    words,phrase = wordlist(text),wordlist(answer)
    if not phrase:
        raise ValueError("Empty reference")
    return any(words[i:i+len(phrase)]==phrase for i in range(len(words)-len(phrase)+1))


def count(rows,arm,pool,gold,bridges):
    stats = Counter()
    for r in rows:
        key = gold[r["id"]]
        answer = key["answer"]
        bridge = bridges[r["id"]]
        i,j = r["first"],r["actions"][arm]
        complete = set((i,j))==set(key["pair"])
        in_text = j is not None and any(contains(pool[x],answer) for x in (i,j))
        prediction = wordlist(r["answers"][arm])
        correct = prediction==wordlist(answer)
        intermediate = not correct and prediction==wordlist(bridge)
        for tag,flag in (("all",True),("reference_pair",complete),("available",in_text),
                         ("absent",not in_text)):
            if flag:
                stats[tag] += 1
                stats[tag+"_correct"] += int(correct)
                stats[tag+"_bridge"] += int(intermediate)
    return dict(stats)


def trace():
    data = json.loads(gzip.decompress(INPUT.read_bytes()))
    gold = b.read(KEY)
    sources = acquire()
    # The HF dataset server returns ordered fields. Re-serialize the source
    # JSONL to check its identity against the published Git blob.
    raw = "".join(json.dumps(row,ensure_ascii=False)+"\r\n" for row in sources).encode()
    oid = sp.check_output(["git","hash-object","--stdin"],input=raw).decode().strip()
    if oid!="5266c4818d16b11e1c9e64e72a6ab0e97a154cca":
        raise ValueError("MultiQ source has changed")
    pub,expected = prepare(sources)
    if gold!=expected or any(v!=data[k] for k,v in pub.items()):
        raise ValueError("Different metadata source")
    bridges = {rank("question/"+r["inputs"]["question"]):r["meta"]["bridge_answers"] for r in sources}
    if any(not isinstance(bridges[k],str) or not wordlist(bridges[k]) for k in gold):
        raise ValueError("Invalid intermediate entity")
    pool = pub["pool"]
    stats = {}
    sensitivity = {}
    for model in b.MODELS:
        if not (DEST/model/"verified.json").exists():
            continue
        rows = b.read(DEST/model/"answers.json")["predictions"]
        stats[model] = {a:count(rows,a,pool,gold,bridges) for a in ARMS}
        # Upper bound on control successes lost to an incomplete query or answer.
        # This arithmetic never changes the reported model predictions.
        sensitivity[model] = {}
        for arm in ARMS:
            no_output = sum(not r["answers"][arm].strip() for r in rows)
            gain = stats[model]["early"]["all_correct"]-stats[model][arm]["all_correct"]
            sensitivity[model][arm] = dict(empty=no_output,net=gain,
                lower_even_if_all_missing_controls_correct=gain-no_output)
    return dict(models=stats,sensitivity=sensitivity,source_blob=oid,reference_available=sum(any(contains(pool[i],ref["answer"])
                for i in ref["pair"]) for ref in gold.values()),n=len(gold),
                bridges_sha256=b.source.digest({k:bridges[k] for k in gold}))


if __name__=="__main__":
    print(json.dumps(trace(),indent=2))
