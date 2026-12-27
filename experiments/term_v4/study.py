"""Two decision stages and explicitly sealed B replies, with common decoder inputs."""
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from random import Random
from .policy import solve

DECODERS = ('map','f1')
ROUTES = ('fixed','adaptive','uniform','semantic','prior')
VARIANTS = ('full','no_cvalue','no_morph','geometry','judge')
ARMS = tuple(f'{route}/{decoder}' for route in ROUTES for decoder in DECODERS) + (
    'no_cvalue/adaptive/f1','no_morph/adaptive/f1','geometry/prior/f1') + tuple(
    f'judge/{state}/{d}' for state in ('mask','show') for d in DECODERS)


def digest(value):
    return sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()


def addresses(plans):
    return tuple(p.address for p in plans)


def prior_plan(doc, model):
    # The static planner has no access to semantic replies.
    problems = model.problems(doc)
    policy,_ = solve(problems)
    blind = solve(problems,(None,)*len(problems))
    return addresses(policy),blind


def after_semantic(doc, model, fixed, s):
    # Neither planner receives the B vector. In particular route selection cannot
    # depend on later token lengths, correctness, or actual counterfactual replies.
    problems = model.problems(doc,s)
    rng=Random(digest((42,doc.uid,'uniform')))
    uniform=tuple(rng.randrange(len(g)) for g in doc.groups)
    plans={'adaptive':solve(problems),'fixed':solve(problems,fixed),
           'uniform':solve(problems,uniform),'semantic':solve(problems,(None,)*len(problems))}
    if any(plans['adaptive'][1]+1e-9 < value for _,value in plans.values()):
        raise ArithmeticError("Infeasible value of information")
    return plans


@dataclass(frozen=True)
class Commitment:
    plans: tuple
    ratio: float
    signature: str


def commit(uid,plans,ratio):
    return Commitment(plans,ratio,digest([uid,plans,ratio]))


def select(doc, committed, ask):
    """Late binding. ask is called once per addressed group, shared by both decoders."""
    if digest([doc.uid,committed.plans,committed.ratio]) != committed.signature:
        raise ValueError("Commitment mismatch")
    pred={k:[] for k in DECODERS}
    offset=0
    used=[]
    for group,plan in zip(doc.groups,committed.plans,strict=True):
        if plan.address is None:
            b=0
        else:
            if not 0 <= plan.address < len(group):
                raise ValueError("Unknown address")
            addr=offset+plan.address
            b=ask(addr)
            if b not in (0,1):
                raise ValueError("Invalid answer")
            used.append((addr,b))
        for key in DECODERS:
            branch=getattr(plan,key)[b]
            pred[key].extend([list(group[i].span) for i in branch])
        offset+=len(group)
    return pred,used


def routed(doc, route):
    flat=iter(route)
    if len(route)!=sum(map(len,doc.groups)) or set(route)-set('SB'):
        raise ValueError("Invalid common routing")
    return replace(doc,groups=tuple(tuple(replace(x,route=next(flat)) for x in group)
                                    for group in doc.groups))


def judge(doc, model, answers):
    """Matched V2 editor interface. Cannot see the unassigned reply at inference."""
    route=[x.route for group in doc.groups for x in group]
    none=(None,)*len(doc.groups)
    prior=solve(model.problems(doc),none)
    bits=tuple((answers.semantic if k=='S' else answers.boundary)[i] for i,k in enumerate(route))
    after=solve(model.problems(doc,bits),none)
    out,trace={},{}
    for state,(plans,value) in [('mask',prior),('show',after)]:
        lock=commit(doc.uid,plans,value)
        pair,used=select(doc,lock,None)
        if used:
            raise ValueError("Additional judge query")
        out.update({f'judge/{state}/{k}':v for k,v in pair.items()})
        trace[state]=dict(plan=lock.signature,ratio=value)
    return out,trace


def predict(doc, model, answers, variant='full'):
    if variant != model.variant:
        raise ValueError("Variant mismatch")
    if variant=='judge':
        return judge(doc,model,answers)
    fixed,blind=prior_plan(doc,model)
    proposals={'prior':blind}
    if variant!='geometry':
        proposals.update(after_semantic(doc,model,fixed,answers.semantic))
    if variant in ('no_cvalue','no_morph'):
        proposals={'adaptive':proposals['adaptive']}
    locked={r:commit(doc.uid,*value) for r,value in proposals.items()}
    predictions,trace={},{}
    for r,plan in locked.items():
        pair,used=select(doc,plan,answers.boundary.__getitem__)
        for k,v in pair.items():
            name=f'{r}/{k}' if variant=='full' else f'{variant}/{r}/{k}'
            if name in ARMS:
                predictions[name]=v
        # The physical answers already exist. These totals describe the online policy.
        calls=[] if r=='prior' else [v[0] for v in answers.costs]
        calls.extend(answers.costs[j][1] for j,b in used)
        trace[r]=dict(plan=plan.signature,targets=[p.address for p in plan.plans],
                      ratio=plan.ratio,answers=[b for j,b in used],queries=len(calls),
                      prompt=sum(t[0] for t in calls),generated=sum(t[1] for t in calls))
    if variant=='full':
        for name in ('adaptive','fixed','uniform'):
            if trace[name]['queries']!=len(answers.semantic)+len(doc.groups):
                raise ValueError("Changed number of checks")
    return predictions,trace
