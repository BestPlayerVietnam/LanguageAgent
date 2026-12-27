"""A small total language for editing flat spans. No examples, text, file access or eval."""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Panel:
    spans: tuple
    tags: tuple
    initial: frozenset


@dataclass(frozen=True, order=True)
class Edit:
    op: str
    where: tuple = ()


def attributes(item, bit):
    if bit not in (0,1) or not item.morphology:
        raise ValueError("Invalid candidate")
    out = {"source="+item.source, "sense="+str(int(bit))}
    for side,tag in (("start",item.morphology[0]),("end",item.morphology[-1])):
        for t in tag.split("|"):
            out.add(side+"="+t.split("/")[0])
    return frozenset(out)


def overlap(a,b):
    return a[0]<b[1] and b[0]<a[1]


def flat(values):
    seq = sorted(values)
    return all(a[1]<=b[0] for a,b in zip(seq,seq[1:]))


def execute(panel, state, edit):
    """Simultaneous edits. An internally conflicting write is atomic within its panel."""
    if edit == Edit("pass"):
        return state
    if edit.op not in ("write","drop") or not edit.where:
        raise ValueError("Unknown transformation")
    matches = {s for s,t in zip(panel.spans,panel.tags,strict=True) if t.issuperset(edit.where)}
    if edit.op=="drop":
        return state-matches
    if not flat(matches):
        return state
    return frozenset(s for s in state if not any(overlap(s,t) for t in matches)) | matches


def validate(edit,vocabulary):
    if edit==Edit("pass"):
        return
    if (edit.op not in ("write","drop") or not edit.where or
            not set(edit.where)<=vocabulary or tuple(sorted(set(edit.where)))!=edit.where):
        raise ValueError("Not a canonical program over the support vocabulary")


def replay(panels,program):
    out = frozenset()
    for panel in panels:
        state = panel.initial
        for edit in program:
            state = execute(panel,state,edit)
        out = out|state
    if not flat(out):
        raise ValueError("Panel partition is not flat")
    return out


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    fn: int

    def f1(self):
        den = 2*self.tp+self.fp+self.fn
        return Fraction(2*self.tp,den) if den else Fraction(0)


def count(predictions, gold):
    nt = np = ng = 0
    for p,g in zip(predictions,gold,strict=True):
        nt += len(p&g)
        np += len(p)
        ng += len(g)
    return Counts(nt,np-nt,ng-nt)


def outcomes(batch,program):
    """Evaluate the same program in every document. Labels never enter replay."""
    return count((replay(panels,program) for panels,_ in batch),(g for _,g in batch))


def vocabulary(batch):
    return frozenset(k for panels,_ in batch for p in panels for tags in p.tags for k in tags)


def trace(batch, vocabulary_, propose, turns, *, reveal):
    """Identical action, observation and final selection opportunities in both arms.

    The caller supplies a pure policy taking the support schema and a history of
    (edit, counts-or-mask) pairs. No target batch is accepted by this interface.
    """
    if vocabulary_!=vocabulary(batch) or turns<=0:
        raise ValueError("Invalid support interface")
    program, history = (), ()
    scores = [outcomes(batch,program)]
    for _ in range(turns):
        edit = propose(tuple(sorted(vocabulary_)),history)
        validate(edit,vocabulary_)
        program += (edit,)
        obs = outcomes(batch,program)
        scores.append(obs)
        history += ((edit,obs if reveal else None),)
    return program,tuple(scores)


def freeze(program,ranking):
    """Pick a prefix on independent ranking blocks. Shorter prefix wins an exact tie."""
    results = [outcomes(ranking,program[:k]) for k in range(len(program)+1)]
    k = max(range(len(results)),key=lambda i:results[i].f1())
    return program[:k],tuple(results)
