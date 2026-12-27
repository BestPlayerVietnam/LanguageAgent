"""One boundary reply per component, with identical first-stage V4 information."""
from dataclasses import dataclass
import numpy as np
from experiments.term_v4 import policy, study
from .history import History, WIDTH, DIM

MODES = ('off','drafts','writer','shuffled','read','closed','blind_write')
KEYS = tuple(k+'/'+d for k in MODES for d in study.DECODERS)


@dataclass(frozen=True)
class Baseline:
    problems: tuple
    prior: tuple
    ratio: float
    channels: tuple


def base(doc, fit, semantic):
    problems = tuple(fit.problems(doc,semantic))
    plans,ratio = policy.solve(problems)
    channels,offset = [],0
    for group in doc.groups:
        part = []
        for x in group:
            table = fit.joint.get(x.source)
            if table is None:
                part.append((.5,.5))
            else:
                h = table[:,int(semantic[offset]),:]
                part.append(tuple(map(float,h[:,1]/h.sum(axis=1))))
            offset += 1
        channels.append(tuple(part))
    return Baseline(problems,plans,ratio,tuple(channels))


def choose(problem, ratio, addr):
    options = problem.options if addr is None else (problem.options[addr],)
    _,_,_,f1,question = max((policy._evaluate(problem.graph,opt,ratio) for opt in options),
                            key=lambda x:x[0])
    return policy.Plan(question.index, f1,
                       tuple(problem.graph.best(x.logits) for x in question.outcomes))


def decide(baseline, i, delta, feedback):
    p,plan = baseline.problems[i],baseline.prior[i]
    if len(delta)!=len(p.logits) or not np.isfinite(delta).all():
        raise ValueError('Bad offset')
    if not np.any(delta):
        return plan
    enriched = policy.Problem(p.graph, np.asarray(p.logits)+delta, baseline.channels[i])
    return choose(enriched,baseline.ratio,None if feedback else plan.address)


def writer_plan(baseline,i,plan,blind):
    """The local recorder never consumes the memory correction or the reported decoder."""
    raw,ratio = baseline.problems[i],baseline.ratio
    if blind:
        decision = raw.graph.best([2*x-ratio for x in raw.mu])
        return (decision,decision)
    if baseline.prior[i].address==plan.address:
        return baseline.prior[i].f1
    return choose(raw,ratio,plan.address).f1


def play(table, baseline, beta, mode, ask, context=None):
    if mode not in MODES or len(baseline.prior)!=len(table.pages) or len(beta)!=DIM:
        raise ValueError('Invalid controller')
    if context is not None and (len(context)!=sum(map(len,table.pages)) or mode not in ('read','closed')):
        raise ValueError('Unpaired context')
    hist = History(table)
    pred = {d:[] for d in study.DECODERS}
    offset, log, head = 0, [], table.signature
    for i,page in enumerate(table.pages):
        x = hist.read(i,mode=='shuffled')
        if mode=='off':
            x[:] = 0.
        if mode=='drafts':
            x[:,2*WIDTH:] = 0.
        if mode=='writer':
            x[:,:2*WIDTH] = 0.
        delta = x@beta
        if context is not None:
            delta += context[offset:offset+len(page)]
        plan = decide(baseline,i,delta,mode=='closed')
        write = writer_plan(baseline,i,plan,mode=='blind_write')
        lock = study.digest([head,i,mode,baseline.ratio,plan,write])
        pos = offset+plan.address
        # The only read of B. Decisions and the two possible memory updates are sealed.
        bit = ask(pos)
        if bit not in (0,1):
            raise ValueError('Unknown response')
        for d in pred:
            pred[d].extend([list(page[j][0]) for j in getattr(plan,d)[bit]])
        hist.append(i,write[bit])
        head = study.digest([lock,bit])
        log.append([plan.address,bit,lock,list(write[bit])])
        offset += len(page)
    return pred,dict(transcript=log,signature=head)


def example(table, baseline, answers):
    """Calibration examples use only previous predictions from an inner held-out block."""
    hist = History(table)
    matrices, offsets, offset = [], [], 0
    for i,(p,plan) in enumerate(zip(baseline.problems,baseline.prior,strict=True)):
        matrices.append(hist.read(i))
        offsets.extend(p.logits)
        bit = answers.boundary[offset+plan.address]
        hist.append(i,plan.f1[bit])
        offset += len(p.logits)
    return (np.vstack(matrices) if matrices else np.empty((0,DIM)), np.asarray(offsets))


def predict(table,baseline,beta,answers):
    out,trace = {}, {}
    for mode in MODES:
        ids = []
        def ask(idx):
            ids.append(idx)
            return answers.boundary[idx]
        pair,events = play(table,baseline,beta,mode,ask)
        costs = [v[0] for v in answers.costs]+[answers.costs[j][1] for j in ids]
        if len(ids)!=len(table.pages) or len(set(ids))!=len(ids):
            raise ValueError('Repeated or missing call')
        trace[mode] = events | dict(queries=len(costs),prompt=sum(v[0] for v in costs),
                                    generated=sum(v[1] for v in costs))
        out.update({mode+'/'+k:v for k,v in pair.items()})
    for k in MODES:
        if k not in ('closed','off'):
            if [x[:2] for x in trace[k]['transcript']]!=[x[:2] for x in trace['off']['transcript']]:
                raise ValueError('Changed control queries')
    return out,trace
