"""Descriptive paired estimates for one fixed set of out-of-fold predictions."""
from collections import Counter
import numpy as np
from experiments.team_score import bootstrap, summary, N_BOOT, f1
from . import source, study

A='adaptive/f1'
F='fixed/f1'
AM='adaptive/map'
FM='fixed/map'
PRIMARY={'feedback':(A,F)}
FACTORIAL={'feedback_map':(AM,FM),'objective_static':(F,FM),
           'objective_adaptive':(A,AM),'interaction':(A,F,AM,FM)}
CONTROL={'vs_uniform':(A,'uniform/f1'),'vs_semantic':(A,'semantic/f1'),
         'semantic_information':('semantic/f1','prior/f1'),'all_checks':(A,'prior/f1'),
         'cvalue':(A,'no_cvalue/adaptive/f1'),'morphology':(A,'no_morph/adaptive/f1'),
         'prior_vs_geometry':('prior/f1','geometry/prior/f1')}
REFERENCE={'v2_id':(A,'id_agent'),'v2_bio':(A,'bio_agent'),
           'v1_rich':(A,'v1_rich'),'v1_serial':(A,'v1_serial6'),'v1_full':(A,'v1_full'),
           'v1_no_roles':(A,'v1_no_roles')}
MATCHED={'llm_message':('id_agent','id_hidden'),
         'structured_message':('judge/show/f1','judge/mask/f1'),
         'structured_map_message':('judge/show/map','judge/mask/map'),
         'matched_objective':('judge/show/f1','judge/show/map'),
         'replacement':('judge/show/f1','id_agent'),
         'message_by_editor':('judge/show/f1','judge/mask/f1','id_agent','id_hidden')}
FAMILIES={'primary':PRIMARY,'factorial':FACTORIAL,'controls':CONTROL,'reference':REFERENCE,'matched':MATCHED}
PAIRS=PRIMARY|FACTORIAL|CONTROL|REFERENCE|MATCHED
V1=('direct','rich','serial6','full','no_roles')
KEYS=study.ARMS+source.BASES+tuple('v1_'+k for k in V1)


def metrics(rows,gold,weights):
    quality,dist={},{}
    for arm in KEYS:
        matrix=[]
        for r,y in zip(rows,gold,strict=True):
            raw=r['pred'][arm]
            pred=set(map(tuple,raw))
            if len(pred)!=len(raw):
                raise ValueError("Duplicated span")
            matrix.append([len(pred&y),len(pred-y),len(y-pred)])
        x=np.array(matrix,dtype=np.int64)
        tp,fp,fn=map(int,x.sum(0))
        quality[arm]=dict(tp=tp,fp=fp,fn=fn,micro=float(f1(x.sum(0))))
        dist[arm]=f1(weights@x)
    draws,comparisons={},{}
    for name,pair in PAIRS.items():
        terms=list(zip((1,-1,-1,1),pair))
        samples=draws[name]=sum(s*dist[k] for s,k in terms)
        point=sum(s*quality[k]['micro'] for s,k in terms)
        comparisons[name]=summary(samples,point,len(PAIRS)*len(source.MODELS))
    diagnostics=Counter()
    usage={k:Counter() for k in study.ROUTES}
    for r,y in zip(rows,gold,strict=True):
        trace=r['trace']['full']
        def pred(k):return set(map(tuple,r['pred'][k]))
        old,new=pred(F),pred(A)
        lost=(y & set(map(tuple,r['catalog'])))-(pred('id_hidden')|pred('id_agent'))
        diagnostics.update(groups=len(trace['fixed']['targets']),
            multi=sum(n>1 for n in r['sizes']),different_docs=int(old!=new),
            changed_route=sum(a!=b for a,b in zip(trace['fixed']['targets'],trace['adaptive']['targets'],strict=True)),
            decision_changes=len(old^new),added_gold=len((new-old)&y),lost_gold=len((old-new)&y),
            removed_false=len((old-new)-y),added_false=len((new-old)-y),absent_v2=len(lost),
            recovered=len(lost&new),recovered_static=len(lost&old))
        for route in study.ROUTES:
            v=trace[route]
            usage[route].update(calls=2+v['queries'],prompt=r['draft_cost'][0]+v['prompt'],
                                generated=r['draft_cost'][1]+v['generated'])
        if trace['fixed']['targets']==trace['adaptive']['targets'] and (
                old!=new or pred(AM)!=pred(FM)):
            raise ValueError("Identical addresses changed outcomes")
    return dict(scores=quality,comparisons=comparisons,diagnostics=diagnostics,
                usage=usage),draws,dist


def evaluate(records,docs,folds):
    gold=[set(map(tuple,d['terms'])) for d in docs]
    names=sorted(set(folds))
    if len(names)<2 or len(docs)!=len(folds):
        raise ValueError("Insufficient independent blocks")
    w=bootstrap(len(names))[:,[names.index(x) for x in folds]]
    if np.any(w@np.array([len(g) for g in gold])==0):
        raise ValueError("Empty gold resample")
    small=source.MODELS[:-1]
    measured,draws,samples={},{},{}
    for m in source.MODELS:
        if [r['id'] for r in records[m]]!=[d['id'] for d in docs]:
            raise ValueError("Document mismatch")
        measured[m],draws[m],samples[m]=metrics(records[m],gold,w)
    means={k:float(np.mean([measured[m]['scores'][k]['micro'] for m in small])) for k in KEYS}
    effects={}
    for group,family in FAMILIES.items():
        for k in family:
            z=np.mean([draws[m][k] for m in small],axis=0)
            point=float(np.mean([measured[m]['comparisons'][k]['delta'] for m in small]))
            effects[k]=summary(z,point,len(family))|dict(group=group)
    large=source.MODELS[-1]
    vs={}
    for m in small:
        for control in ('v1_direct','v1_rich',A):
            point=measured[m]['scores'][A]['micro']-measured[large]['scores'][control]['micro']
            vs[m+' vs 27B '+control]=summary(samples[m][A]-samples[large][control],point,3*len(small))
    return dict(documents=len(docs),gold=sum(map(len,gold)),blocks=len(names),bootstrap=N_BOOT,
                families=FAMILIES,models=measured,means=means,small=effects,vs_large=vs)
