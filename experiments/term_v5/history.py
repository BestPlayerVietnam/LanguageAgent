"""Past named decisions held outside the LLM. No training labels in this module."""
from collections import defaultdict
from dataclasses import dataclass
from random import Random
from types import SimpleNamespace
import numpy as np
from experiments.term_v3 import memory
from experiments.term_v4 import model, study

# Per role: negative/positive span, observed O/B/I at start and inside.
WIDTH = 8
DIM = WIDTH * 3


@dataclass(frozen=True)
class Book:
    uid: str
    tokens: tuple
    # (interval, vote by terminologist, vote by linguist) grouped as in V3
    pages: tuple
    signature: str


def book(view, doc):
    if view['id'] != doc.uid:
        raise ValueError('Unpaired memory')
    groups = [[SimpleNamespace(lo=x.span[0],hi=x.span[1],sources=x.source)
               for x in group] for group in doc.groups]
    table = memory.build(doc.uid, groups)
    lines = table.blocks['real'].splitlines()
    rows = []
    for line,x in zip(lines,model.flatten(doc),strict=True):
        addr,a,b = line.split()
        lo,hi = map(int,addr.split('-'))
        if (lo-1,hi)!=x.span or hi>len(view['tokens']) or not 1<=lo<=hi:
            raise ValueError('Unaligned votes')
        rows.append((x.span,int(a),int(b)))
    pages,offset = [],0
    for g in groups:
        page = tuple(rows[offset:offset+len(g)])
        if not page or (pages and min(x[0][0] for x in page)<max(x[0][1] for x in pages[-1])):
            raise ValueError('Invalid component order')
        pages.append(page)
        offset += len(page)
    return Book(doc.uid,tuple(t.casefold() for t in view['tokens']),tuple(pages),
                study.digest([doc.uid,table.blocks['real']]))


def frequencies(records, size, rng=None):
    """Shuffle only values, jointly over the three roles within the observed prefix."""
    sums = {}
    counts = defaultdict(int)
    votes = [v for k,v in records]
    if rng is not None:
        rng.shuffle(votes)
    for (key,_),v in zip(records,votes,strict=True):
        counts[key] += 1
        if key not in sums:
            sums[key] = np.zeros((3,size))
        for i,j in enumerate(v):
            sums[key][i,j] += 1.
    return {k:x/counts[k] for k,x in sums.items()}


class History:
    def __init__(self, table):
        self.table = table
        self.spans, self.tokens = [], []
        self.cursor = 0

    def read(self, i, shuffle=False):
        if i!=self.cursor:
            raise ValueError('Out of order read')
        rng = Random(study.digest([42,self.table.uid,i,'prefix'])) if shuffle else None
        spans = frequencies(self.spans,2,rng)
        tokens = frequencies(self.tokens,3,rng)
        rows = []
        for (lo,hi),a,b in self.table.pages[i]:
            words = self.table.tokens[lo:hi]
            row = np.zeros((3,WIDTH))
            if words in spans:
                row[:,:2] = spans[words]
            if words[0] in tokens:
                row[:,2:5] = tokens[words[0]]
            for word in words[1:]:
                if word in tokens:
                    row[:,5:8] += tokens[word]/(len(words)-1)
            rows.append(row.reshape(-1))
        return np.stack(rows)

    def append(self, i, writer):
        if i!=self.cursor:
            raise ValueError('Out of order write')
        page = self.table.pages[i]
        if len(set(writer))!=len(writer) or not set(writer)<=set(range(len(page))):
            raise ValueError('Invalid writer selection')
        lo = page[0][0][0]
        hi = max(x[0][1] for x in page)
        tags = [[0,0,0] for _ in range(lo,hi)]
        records = []
        for j,((start,end),a,b) in enumerate(page):
            votes = (a,b,int(j in writer))
            records.append((self.table.tokens[start:end],votes))
            for role,selected in enumerate(votes):
                if selected:
                    for k in range(start,end):
                        if tags[k-lo][role]:
                            raise ValueError('Nonflat role output')
                        tags[k-lo][role] = 1 if k==start else 2
        self.spans.extend(records)
        self.tokens.extend((self.table.tokens[lo+k],tuple(v)) for k,v in enumerate(tags))
        self.cursor += 1
