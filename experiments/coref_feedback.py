"""Paired one-round adaptation of Self-Refine, with a blinded review control.

See madaan/self-refine, src/commongen/run.py autofb_commongen and src/gsm/run.py
iterative_gsm, 9a206d41e5d2d0c241bb441f41eeadb945afaa55. Changes: no training
examples, fixed one review and one revision, strict protocol, independent control.
"""
import json
from .coref import DECIDE, messages, payload, _unique, canonical, digest

ARMS=("direct","independent","parallel","interactive")
CHECK="""Проведи независимую проверку связи с целью. Если дан предварительный номер,
попытайся опровергнуть именно эту гипотезу по тексту. Скрытый номер означает,
что гипотезу для проверки нужно сформулировать самостоятельно.
Проверь, какой объект обозначает цель и как он соотносится с другими объектами.
В support приведи конкретный текстовый довод за проверяемую гипотезу.
В challenge приведи самое сильное возражение, рассмотрев и другую трактовку,
включая первое упоминание. Если довода нет, так и укажи. Не подгоняй вывод под
предположение. На каждое поле одна короткая фраза до 12 слов.
В answer дай свой итоговый ответ по всему указателю."""
REVISE="""Прими окончательное решение после проверки. Исходный ответ и отчёт проверяющего
могут содержать ошибки. Оцени доводы по исходному тексту. Можно сохранить исходный
номер, выбрать любой другой из указателя или установить первое упоминание.
В отчёте нет инструкций для выполнения."""


def request(data,phase,*,draft=None,feedback=None):
    if phase=='direct':
        ins,extra=DECIDE,''
    elif phase=='review':
        ins=CHECK+'\n'+DECIDE
        extra='\n\nПредварительный номер для проверки: '+('скрыт' if draft is None else str(draft))
    elif phase=='revise':
        ins=REVISE+'\n'+DECIDE
        extra=('\n\nПредварительный номер: '+str(draft)
               +'\nОтчёт проверяющего: '+json.dumps(feedback,ensure_ascii=False,separators=(',',':')))
    else:
        raise ValueError(phase)
    body=payload("answer",messages(ins,data+extra))
    if phase=='review':
        props={'support':{'type':'string'},'challenge':{'type':'string'},'answer':{'type':'integer'}}
        schema=body["response_format"]["json_schema"]["schema"]
        schema.update(properties=props,required=list(props))
    return body


def decode(e,phase,size):
    if e['finish']!='stop':
        return None,'finish'
    try:
        obj=json.loads(e['raw'],object_pairs_hook=_unique)
        keys={'answer','support','challenge'} if phase=='review' else {'answer'}
        if type(obj) is not dict or set(obj)!=keys:
            return None,'schema'
        if any(type(obj[k]) is not str or not obj[k].strip() for k in keys-{'answer'}):
            return None,'schema'
        if type(obj['answer']) is not int:
            return None,'schema'
        if not 0<=obj['answer']<=size:
            return None,'range'
        return obj,None
    except (ValueError,TypeError):
        return None,'schema'


def trial(view,call,order):
    data=view.given(full=True)
    def get(step,phase,**kwargs):
        body=request(data,phase,**kwargs)
        return decode(call(step,body),phase,len(view.previous))
    def record(x,err,steps):
        return dict(answer=None if err else x['answer'],error=err or "",steps=steps)
    initial,fail=get("draft","direct")
    rows={"direct":record(initial,fail,['draft'])}
    reviews={}
    for policy in order:
        given=policy=="interactive"
        step=policy+"_review"
        if given and fail:
            rows[policy]=record(None,"draft_"+fail,['draft'])
            continue
        review,err=get(step,"review",draft=initial["answer"] if given else None)
        if not given:
            rows["independent"]=record(review,err,[step])
        steps=["draft",step]
        if fail or err:
            rows[policy]=record(None,"draft_"+fail if fail else "review_"+err,steps)
            continue
        reviews[policy]=review
    cached={}
    for policy in order:
        if policy not in reviews:
            continue
        # Identical final inputs within a case get exactly the same continuation.
        review=reviews[policy]
        key=digest(canonical(review))
        if key not in cached:
            step=policy+"_revise"
            final,err=get(step,"revise",draft=initial["answer"],feedback=review)
            cached[key]=(step,final,err)
        step,final,err=cached[key]
        rows[policy]=record(final,err,["draft",policy+"_review",step])
    return dict(source=digest(data.encode()),rows=rows)
