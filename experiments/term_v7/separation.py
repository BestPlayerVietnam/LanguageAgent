"""Label-free overlap audit of the unsplit source archive. Output is counts only."""
import csv
from hashlib import sha256
import io
from pathlib import Path
import re
import zipfile
from languageagent.corpus import SHA
from experiments.term_v7_challenge import read,tokenize,FILES
from experiments.term_v2.run import save
from .data import ROOT


def audit():
    path = Path("data/ruserrc_v2.zip")
    if sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError("Source archive mismatch")
    with zipfile.ZipFile(path) as z:
        def words(name):
            body = io.StringIO(z.read(name).decode("utf-8-sig"))
            rows = csv.reader(body)
            col = next(rows).index("token")
            return tokenize(" ".join(r[col] for r in rows))
        original = [words(name) for name in z.namelist()
                    if re.fullmatch(r"ruserrc_v2/texts/\d+_\d+\.csv",name)]
    ref = read("ius")
    index = {}
    for d,doc in enumerate(ref):
        for j,t in enumerate(doc):
            index.setdefault(t,[]).append((d,j))
    # Longest exact common phrase over all document pairs. Do not retain matching text.
    best = []
    for doc in original:
        longest = 0
        for i,t in enumerate(doc):
            for d,j in index.get(t,[]):
                if min(len(doc)-i,len(ref[d])-j)<=longest:
                    continue
                k = 1
                while i+k<len(doc) and j+k<len(ref[d]) and doc[i+k]==ref[d][j+k]:
                    k += 1
                longest = max(k,longest)
        best.append(longest)
    return dict(reference=FILES["ius"],source=SHA,documents=len(original),external=len(set(ref)),
                complete_matches=len(set(original)&set(ref)),longest=max(best),
                contains_whole_source=sum(k==len(t) for k,t in zip(best,original,strict=True)),
                shared_runs={str(n):sum(k>=n for k in best) for n in (5,10,20)})


if __name__=="__main__":
    result = audit()
    save(ROOT/"separation.json",result)
    print(result)
