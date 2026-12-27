"""Two distinct questions, one controlled communication channel."""
import json
from .coref import _unique, digest, messages, payload
from .coref_feedback import request, decode

ARMS=("direct","blind","linked")
DESIGN={"lab":(12,20),"rucoco":(60,4),"litbank":(40,6)}
RANK="""Реши условную задачу. Предположи, что объект цели уже упоминался.
Какое более раннее упоминание из всего указателя с наибольшей вероятностью
обозначает этот же объект? В answer верни один номер из указателя, начиная с 1.
Даже если предположение сомнительно, выбери лучший вариант при этом условии.
Вопрос о самом наличии связи решается отдельно."""
DETECT="""Установи, встречался ли объект цели ранее. В linked верни true, если
хотя бы одно упоминание из всего указателя обозначает этот же объект, иначе false.
Кандидат, если он показан, выбран при условном предположении о наличии связи.
Само предложение кандидата ничего не доказывает. Учитывай весь указатель,
даже если конкретный кандидат ошибочен."""


def detect(data,address):
    suffix="\n\nУсловный кандидат: "+('скрыт' if address is None else str(address))
    body=payload("answer",messages(DETECT,data+suffix))
    schema=body["response_format"]["json_schema"]["schema"]
    schema.update(properties={"linked":{"type":"boolean"}},required=["linked"])
    return body


def binary(e):
    if e["finish"]!="stop":
        return None,"finish"
    try:
        obj=json.loads(e["raw"],object_pairs_hook=_unique)
        if type(obj) is dict and set(obj)=={"linked"} and type(obj["linked"]) is bool:
            return obj["linked"],""
    except (ValueError,TypeError):
        pass
    return None,"schema"


def trial(view,call,order):
    data=view.given(full=True)
    n=len(view.previous)
    direct,err=decode(call("direct",request(data,"direct")),"direct",n)
    rows={"direct":dict(answer=None if err else direct["answer"],error=err or "",steps=["direct"])}
    proposal,fail=decode(call("rank",payload("answer",messages(RANK,data))),"direct",n)
    if not fail and not proposal["answer"]:
        fail="range"
    address=None if fail else proposal["answer"]
    for policy in order:
        if fail:
            rows[policy]=dict(answer=None,error="rank_"+fail,steps=["rank"])
            continue
        yes,error=binary(call(policy,detect(data,address if policy=="linked" else None)))
        rows[policy]=dict(answer=None if error else (address if yes else 0),
                          error=error,steps=["rank",policy])
    return dict(source=digest(data.encode()),candidate=address,rows=rows)
