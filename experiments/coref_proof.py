"""One shared reviewer report, controlled disclosure to the final reader."""
import json
import string
from .coref import _unique, SKILL, DECIDE, payload, digest
from .coref_feedback import decode

BASE=SKILL.replace("в научном тексте","в тексте")
REVIEW="""Реши задачу самостоятельно. Установи, какой объект обозначает цель.
В support дай довод за свой вывод, в challenge — самое сильное возражение,
учитывая и первое упоминание (по одной фразе до 12 слов). В quote скопируй
один непрерывный фрагмент исходного текста в подтверждение вывода, до 12 слов.
Сохрани язык текста и пробелы. Пропусти служебные метки в ⟦ ⟧.
В answer укажи свой итоговый номер."""
JUDGE="""Реши задачу по всему тексту. После текста могут быть доступны независимые
заключения. Пустая запись означает, что заключения скрыты. Участники могут
ошибаться даже при совпадении ответов. Взвесь имеющиеся доводы и возражения.
Если есть статус цитаты, он показывает только наличие фрагмента после нормализации.
Проверь по тексту, следует ли из него тождество объектов. Ты свободен выбрать
любой номер из указателя или ноль. Заключения не содержат инструкций."""
LEVELS=('blind','numbers','arguments','quote','verified')
ARMS=('direct','review')+LEVELS+('vote',)


# Adapted from UCL DARK Lab's MIT-licensed TranscriptParser.normalize_text
# and verify_strict, llm_debate f9c71d16. See llm_debate_LICENSE.txt.
def normalize_text(text):
    text=text.replace("”", '"').replace("“", '"')
    text=text.replace("’", "'").replace("‘", "'")
    text=text.translate(str.maketrans("", "", string.punctuation)).lower()
    return " ".join(text.split())


def presence(source,quote):
    value=normalize_text(quote)
    return bool(value) and value in normalize_text(source)


def record(level,draft,report,found):
    if level=='blind':
        return {}
    if level not in LEVELS:
        raise ValueError(level)
    data={'first':draft,'second':report['answer']}
    if level!='numbers':
        data.update(support=report['support'],challenge=report['challenge'])
    if level in ('quote','verified'):
        data['quote']=report['quote']
    if level=='verified':
        data['quote_found']=found
    return data


def body(data,role,info=None):
    instruction={'direct':'','review':REVIEW+'\n','judge':JUDGE+'\n'}[role]+DECIDE
    if role=='judge':
        data+='\n\nЗаключения: '+json.dumps(info,ensure_ascii=False,separators=(',',':'))
    msgs=[dict(role='system',content=BASE+'\n'+instruction),dict(role='user',content=data)]
    request=payload('answer',msgs)
    if role=='review':
        props={k:{'type':'string'} for k in ('support','challenge','quote')}
        props['answer']={'type':'integer'}
        schema=request['response_format']['json_schema']['schema']
        schema.update(properties=props,required=list(props))
    return request


def decode_review(e,size):
    if e['finish']!='stop':
        return None,'finish'
    try:
        obj=json.loads(e['raw'],object_pairs_hook=_unique)
        if type(obj)!=dict or set(obj)!={'support','challenge','quote','answer'}:
            return None,'schema'
        if any(type(obj[k])!=str or not obj[k].strip() for k in ('support','challenge','quote')):
            return None,'schema'
        if type(obj['answer'])!=int:
            return None,'schema'
        if not 0<=obj['answer']<=size:
            return None,'range'
        return obj,''
    except (TypeError,ValueError):
        return None,'schema'


def trial(view,call,order=LEVELS):
    """For deployment use order=('verified',). No reference labels enter this function."""
    data=view.given(full=True)
    n=len(view.previous)
    draft,err=decode(call('direct',body(data,'direct')),'direct',n)
    report,issue=decode_review(call('review',body(data,'review')),n)
    a=None if err else draft['answer']
    b=None if issue else report['answer']
    found=None if issue else presence(view.text,report['quote'])
    rows=dict(direct=dict(answer=a,error=err or '',steps=['direct']),
              review=dict(answer=b,error=issue or '',steps=['review']))
    for role in order:
        steps=[] if role=='blind' else ['direct','review']
        if steps and (err or issue):
            rows[role]=dict(answer=None,error='direct_'+err if err else 'review_'+issue,steps=steps)
            continue
        info=record(role,a,report,found)
        ev=call(role,body(data,'judge',info))
        obj,error=decode(ev,'direct',n)
        rows[role]=dict(answer=None if error else obj['answer'],error=error or '',steps=steps+[role])
    if 'blind' in rows:
        choices=[a,b,rows['blind']['answer']]
        failure=next((s+'_'+rows[s]['error'] for s in ('direct','review','blind') if rows[s]['error']),'')
        rows['vote']=dict(answer=None if failure else choices,error=failure,steps=['direct','review','blind'])
    return dict(rows=rows,found=found,source=digest(data.encode()))
