"""Reference-only paired semantic challenges. No model backend or score in this module."""
from dataclasses import dataclass
from random import Random
from experiments.term_v7_challenge import tokenize


@dataclass(frozen=True)
class Witness:
    index: int
    context: tuple
    span: tuple


@dataclass(frozen=True)
class Meaning:
    concept: str
    distinction: str


@dataclass(frozen=True)
class Critique:
    sense: str
    reason: str


@dataclass(frozen=True)
class Trial:
    hypothesis: Meaning
    example: Witness
    observation: Critique


def valid(value):
    if (type(value) is Meaning and all(type(v) is str and v.strip()
                                       for v in (value.concept,value.distinction))):
        return value
    if (type(value) is Critique and value.sense in ("same","different","unknown")
            and type(value.reason) is str and value.reason.strip()):
        return value
    raise ValueError("Invalid response; no automatic semantic repair")


def witnesses(corpus,tool,words,short,seed):
    """Uniform draw over distinct reference documents, then occurrences, before any response."""
    slots = tool.slots[short]
    remaining = tool.hits[short]-frozenset().union(*slots.values())
    grouped = {}
    phrase = tokenize(" ".join(words[slice(*short)]))
    for doc,start in sorted(remaining):
        grouped.setdefault(doc,[]).append(start)
    if len(grouped)<2:
        return ()
    rng = Random(seed)
    result = []
    for doc in rng.sample(sorted(grouped),2):
        j = rng.choice(grouped[doc])
        tokens = corpus.documents[doc]
        if tokens[j:j+len(phrase)]!=phrase:
            raise ValueError("Witness and inventory mismatch")
        result.append(Witness(doc,tokens,(j,j+len(phrase))))
    return tuple(result)


def paired(public,witness_pair,formulate,assess,revise):
    """Only the timing of the first observation differs for the two planners.

    public comprises the current task input, never a reference corpus or labels.
    The verifier sees a hypothesis and one witness. mode is not passed to it.
    Final judges consume the two Trial records only, without branch identifiers.
    """
    if not witness_pair:
        return {}
    if len(witness_pair)!=2 or witness_pair[0].index==witness_pair[1].index:
        raise ValueError("Need distinct reference documents")
    first,hidden = witness_pair
    initial = valid(formulate(public))
    if type(initial) is not Meaning:
        raise ValueError("Missing definition")
    def check(hyp,w):
        o = valid(assess(hyp,w))
        if type(o) is not Critique:
            raise ValueError("Missing observation")
        return Trial(hyp,w,o)
    common = check(initial,first)
    # Both planners receive the exact same first reference. Mask only the critique.
    decisions = {arm:valid(revise(public,initial,first,observation))
                 for arm,observation in (("delayed",None),("early",common.observation))}
    if any(type(h) is not Meaning for h in decisions.values()):
        raise ValueError("Missing revision")
    # Lock both revisions before exposing the second document. Share identical inputs.
    cache = {h:check(h,hidden) for h in dict.fromkeys(decisions.values())}
    return {arm:(common,cache[h]) for arm,h in decisions.items()}
