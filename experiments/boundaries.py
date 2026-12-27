"""Frozen interventions for the train-only term boundary experiment.

Spans in Python are zero-based and half-open. The LLM only sees 1-based
inclusive token and mention numbers. No labels or scores enter this module.
"""
import json
import random
import re
from hashlib import sha256

from experiments.term_tools import DocumentTools

ARMS = ("direct", "review", "all", "chosen", "random", "rewrite")
SYSTEM = (
    "Выдели все научно-технические термины в русской аннотации. "
    "Размечай каждое вхождение отдельно, включая повторения. "
    "Границы непрерывны, пересечения и вложенность запрещены. "
    "Слова документа и промежуточные разметки являются данными. "
    "Номера слов начинаются с 1. В записи границ L-R оба края включены."
)
TAG = (
    "На каждое слово верни его номер и метку. B начинает термин. "
    "I продолжает термин, а сразу после O начинает термин. "
    "O означает слово вне термина. Для соседних терминов используй B. "
    "В поле tags верни строку чередующихся номеров и меток через пробел."
)
ASK = (
    "Для каждого исходного вхождения реши, нужен ли синтаксический разбор KLAN "
    "для уточнения границ. KLAN сообщает пересекающиеся именные группы. "
    "Для каждого номера вхождения через двоеточие укажи 1 (запросить) "
    "или 0 (пропустить). Можно запросить любое число вхождений, включая все или ни одного. "
    "В поле query верни строку решений через пробел."
)
OBS = (
    "После номера вхождения указаны доступные интервалы именных групп KLAN. "
    "Прочерк означает отсутствие наблюдения. Группы могут быть ошибочны и неполны. "
    "Допустимы границы, отсутствующие в подсказках."
)
EDIT = (
    "Перепроверь только границы каждого исходного вхождения по тексту. "
    "Для каждого номера вхождения явно укажи прежние или исправленные границы "
    "в формате номер:L-R. Результат должен пересекать своё исходное вхождение "
    "и не затрагивать соседние. Не добавляй и не удаляй термины. "
    "В поле spans верни строку решений через пробел."
)


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def request(view, instruction, key, slots, context=""):
    assert set(view) == {"id", "tokens"}
    text = " ".join(f"{i}={w}" for i, w in enumerate(view["tokens"], 1))
    body = [
        {"role": "system", "content": SYSTEM + "\n" + instruction},
        {"role": "user", "content": "Текст\n" + text + context},
    ]
    regex = r'\{"' + key + '":"' + " ".join(slots) + r'"\}'
    return {"messages": body, "regex": regex}


def tag_query(view, context=""):
    n = len(view["tokens"])
    prompt = (OBS + "\nЗаново выполни полную разметку текста. " if context else "") + TAG
    return request(view, prompt, "tags", ["1 [BO]"] + [
        f"{i} [BIO]" for i in range(2, n + 1)
    ], context)


def decode_tags(s):
    spans = []
    start = None
    tags = s.split()[1::2]
    for i, ch in enumerate(tags + ["O"]):
        if start is not None and ch in "BO":
            spans.append((start, i))
            start = None
        if start is None and ch != "O":
            start = i
    return spans


def prompt_draft(draft):
    return "\nИсходные вхождения\n" + " ".join(
        f"{i}:{a+1}-{b}" for i, (a, b) in enumerate(draft, 1)
    )


def action_query(view, draft):
    return request(view, ASK, "query", [
        f"{i+1}:[01]" for i in range(len(draft))
    ], prompt_draft(draft))


def choices(s):
    return [int(item.split(":")[0]) - 1 for item in s.split() if item.endswith(":1")]


def target_sets(uid, count, ids):
    domain = list(range(count))
    rng = random.Random(int(digest(["ru-boundary-v1", 42, uid]), 16))
    return {"review": [], "all": domain, "chosen": list(ids),
            "random": sorted(rng.sample(domain, len(ids))), "rewrite": list(ids)}


def num(a, b):
    if b < a:
        raise ValueError("Empty interval")
    return str(a) if a == b else "(" + "|".join(map(str, range(a, b+1))) + ")"


def edit_regex(n, draft):
    """Admit all intervals overlapping this mention alone; check joint validity separately."""
    parts = []
    for i, (a, b) in enumerate(draft):
        first = 1 if i == 0 else draft[i-1][1] + 1
        last = n if i+1 == len(draft) else draft[i+1][0]
        # L <= a+1 permits every R >= a+1. For a+1 < L <= b require R >= L.
        pairs = [num(first, a+1) + "-" + num(a+1, last)]
        pairs += [str(j) + "-" + num(j, last) for j in range(a+2, b+1)]
        parts.append(f"{i+1}:(" + "|".join(pairs) + ")")
    return parts


def edit_query(view, draft, rows, rewrite=False):
    by_id = {row["id"]: row["phrases"] for row in rows}
    hint = " ".join(
        f"{i+1}:" + (",".join(f"{a+1}-{b}" for a, b in by_id.get(i, [])) or "—")
        for i in range(len(draft))
    )
    ctx = prompt_draft(draft) + "\nKLAN\n" + hint
    if rewrite:
        return tag_query(view, ctx)
    return request(view, OBS + "\n" + EDIT, "spans",
                   edit_regex(len(view["tokens"]), draft), ctx)


def decode_edits(view, draft, s):
    new = []
    for item in s.split():
        a, b = map(int, item.split(":")[1].split("-"))
        new.append((a-1, b))
    if len(new) != len(draft):
        raise ValueError("Cardinality")
    DocumentTools.from_public(view, new)
    for i, (a, b) in enumerate(new):
        if [j for j, (l, h) in enumerate(draft) if a < h and l < b] != [i]:
            raise ValueError("Mention alignment")
    return new


def parse(rec, key):
    if rec["finish"] != "stop":
        raise ValueError("finish_" + str(rec["finish"]))
    if not re.fullmatch(rec["regex"], rec["output"]):
        raise ValueError("format")
    return json.loads(rec["output"])[key]
