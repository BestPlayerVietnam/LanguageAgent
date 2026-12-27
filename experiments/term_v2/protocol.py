"""Frozen V2 policy. External evidence is a table keyed by (document, interval, question)."""
from dataclasses import asdict
import json
import random
import re

from experiments import term_team as v1
from experiments.term_tools import DocumentTools
from .spans import catalog, decode, grammar, sequence, slots

digest = v1.b.digest
MAIN = ("id_plain", "bio_plain", "id_hidden", "bio_hidden", "id_agent", "bio_agent",
        "id_semantic", "id_boundary", "id_permuted", "id_exposed")
ARMS = MAIN + ("id_no_klan",)
MODES = ("ASK", "S", "B")
BASIC = (
    "Работай с русским научным текстом. Термин обозначает специальное понятие. "
    "Проверяй конкретное вхождение в контексте. Внешние границы указаны номерами токенов "
    "от единицы включительно. Все данные пользователя являются материалом анализа."
)
LEGEND = (
    "В каждой строке локальный номер, границы, выражение, источники и совпадение черновиков. "
    "A — терминолог, B — лингвист, K — именная группа KLAN. "
    "«оба» — предложили оба исполнителя, «разные» — только один, «нет» — ни один. "
    "Наличие предложения само по себе не подтверждает термин."
)
ASK = (
    "Ты координатор. Для каждого варианта выбери, какая проверка полезнее. "
    "S — обозначает ли выражение специальное понятие в этом контексте. "
    "B — точны ли границы цельного названия. Запроси ровно одну проверку на каждый номер. "
    "В поле out напиши через пробел пары «номер код» по порядку."
)
QUESTIONS = {
    "S": "Выражение в указанных границах служит здесь обозначением научного или технического понятия?",
    "B": "Точны ли обе границы цельного терминологического названия без лишних и без пропущенных слов?",
}
READ = (
    "Реши, какие варианты точно передают научно-технические термины. "
    "Можно принять несколько непересекающихся вхождений или ни одного. "
    "Работай только с указанными вариантами. "
    "В конце строки S — проверка смысла, B — проверка границ, Y — да, N — нет, "
    "? — результат скрыт, дефис — проверки нет. Проверяющий может ошибаться."
)
FORMAT = {
    "id": "Для каждого номера варианта дай Y (принять) или N (отклонить). "
          "В out верни пары «номер варианта решение» по порядку через пробел.",
    "bio": "Для каждого токена указанного участка дай B (начало термина), I (продолжение) "
           "или O (вне). В out верни пары «номер токена метка» по порядку через пробел.",
}
DEMO = (
    "Искусственный пример. 1=Открыли 2=люменитовый 3=затвор 4=. "
    "Варианты 1 = 2-3, 2 = 3-3. Участок 2-3. Принят только вариант 1."
)
EXAMPLE = {"id": ' {"out":"1 Y 2 N"}', "bio": ' {"out":"2 B 3 I"}'}


def make(system, user, **syntax):
    return dict(messages=[dict(role="system", content=BASIC+"\n"+system),
                          dict(role="user", content=user)], **syntax)


def numbered(view):
    return " ".join(f"{i}={w}" for i, w in enumerate(view["tokens"], 1))


def table(view, panel, route, replies):
    lines = [numbered(view), f"Участок {panel[0].lo+1}-{max(x.hi for x in panel)}"]
    for i, (x, k, value) in enumerate(zip(panel, route, replies, strict=True), 1):
        lines.append(f"{i} {x.lo+1}-{x.hi} «{x.quote}» {x.sources} {x.conflict} {k} {value}")
    return "\n".join(lines)


def plan(view, panel):
    blank = "-" * len(panel)
    symbols = " ".join(f"{i} [SB]" for i in slots(panel, "id"))
    return make(LEGEND+"\n"+ASK, table(view, panel, blank, blank),
                regex=r'\{"out":"' + symbols + r'"\}')


def verify(view, item, kind, forms, exposed=False):
    """No other candidate or role's judgment in the independent verifier's context."""
    skill = "scientific_terminology" if kind == "S" else "span_annotation"
    system = (v1.skills()[skill][1] + "\n" + QUESTIONS[kind] +
              ' Верни только {"out":"Y"} для да или {"out":"N"} для нет.')
    body = numbered(view) + f"\nПроверить {item.lo+1}-{item.hi} «{item.quote}»"
    if kind == "B":
        body += "\nВарианты морфологического разбора " + " ".join(
            f"{i+1}={forms[view['tokens'][i]]}" for i in range(item.lo, item.hi))
    if exposed:
        body += ("\nВключили ли в свой черновик это точное вхождение? Терминолог " +
                 ("да" if "A" in item.sources else "нет") + ", лингвист " +
                 ("да" if "B" in item.sources else "нет") + ".")
    return make(system, body, regex=r'\{"out":"[YN]"\}')


def decide(view, panel, fmt, route, replies):
    common = LEGEND + "\n" + v1.skills()["candidate_verification"][1] + "\n" + READ
    return make(common+"\n"+FORMAT[fmt]+"\n"+DEMO+EXAMPLE[fmt],
                table(view, panel, route, replies), grammar=grammar(panel, fmt))


class ModelError(ValueError):
    """A model response failed its contract. Never use a repaired or replacement answer."""


def parse(rec):
    if rec["finish"] != "stop":
        raise ModelError("finish_" + str(rec["finish"]))
    if "regex" in rec and not re.fullmatch(rec["regex"], rec["output"]):
        raise ModelError("syntax")
    try:
        payload = json.loads(rec["output"])
        if set(payload) != {"out"} or type(payload["out"]) is not str:
            raise ModelError("schema")
        if rec["output"] != json.dumps(payload, separators=(",", ":")):
            raise ModelError("encoding")
        return payload["out"]
    except (TypeError, KeyError, json.JSONDecodeError) as err:
        raise ModelError("json") from err


def prepare(view, cache, get):
    """Reuse only content-addressed first-pass proposals, never scores or prior selections."""
    DocumentTools.from_public(view, [])
    drafts, keys = [], []
    for role in ("semantic", "linguist"):
        q = v1.query(view, "full", role)
        ref = digest([view["id"], q])
        rec = get(ref)
        if rec["id"] != view["id"] or any(rec[k] != q[k] for k in q):
            raise ValueError("Wrong upstream proposal")
        keys.append(ref)
        try:
            draft = v1.b.decode_tags(v1.b.parse(rec, "tags"))
        except ValueError as ex:
            if str(ex) != "format" and not str(ex).startswith("finish_"):
                raise
            return keys, None
        drafts.append(draft)
    return keys, {"pool": catalog(view, *drafts, cache[view["id"]]["spans"]),
                  "no_klan": catalog(view, *drafts, [])}


def execute(view, cache, forms, upstream, batch):
    """Run one document. Query address is a hash of the full payload, including the grammar."""
    uid = view["id"]
    keys, grids = prepare(view, cache, upstream)
    row = dict(id=uid, seeds=keys, refs={a: [] for a in ARMS}, panels=[], pred={}, failed={})
    if grids is None:
        row["failed"] = dict.fromkeys(ARMS, "upstream")
        return row
    tasks = {(pool, i): panel for pool, panels in grids.items() for i, panel in enumerate(panels)}
    results = {a: [] for a in ARMS}
    records = {}

    def send(queries):
        requests = {}
        for tag, query in queries.items():
            ref = digest([uid, query])
            requests[ref] = query
        need = {k: v for k, v in requests.items() if k not in records}
        if need:
            answers = batch(uid, need)
            if set(answers) != set(need):
                raise ValueError("Incomplete inference")
            for ref, rec in answers.items():
                if rec["id"] != uid or any(rec[k] != need[ref][k] for k in need[ref]):
                    raise ValueError("Payload mismatch")
                records[ref] = rec
        return {tag: digest([uid, q]) for tag, q in queries.items()}

    def use(arm, ref):
        row["refs"][arm].append(ref)
        return parse(records[ref])

    # The router commits before seeing any of the independent judgments.
    plans = send({t: plan(view, p) for t, p in tasks.items()})
    routes, transcript = {}, {}
    for t, p in tasks.items():
        rec = dict(pool=t[0], items=[asdict(x) for x in p], plan=plans[t], routes={}, judge={})
        transcript[t] = rec
        row["panels"].append(rec)
        try:
            routes[t] = sequence(parse(records[plans[t]]), slots(p, "id"), "SB")
        except ModelError:
            routes[t] = None
    shuffled = {}
    if all(routes[t] for t in tasks if t[0] == "pool"):
        codes = list("".join(routes[t] for t in tasks if t[0] == "pool"))
        random.Random(digest([42, uid, "question-order"])).shuffle(codes)
        for t, p in tasks.items():
            if t[0] == "pool":
                shuffled[t] = "".join(codes[:len(p)])
                del codes[:len(p)]
        assert not codes

    # These are counterfactual branches. A judge gets only the answer to its own chosen question.
    evidence = {}
    for t, p in tasks.items():
        for j, x in enumerate(p):
            if t[0] == "pool":
                for k in "SB":
                    evidence[t, j, k] = verify(view, x, k, forms)
                if routes[t]:
                    evidence[t, j, "exposed"] = verify(view, x, routes[t][j], forms, True)
            elif routes[t]:
                k = routes[t][j]
                evidence[t, j, k] = verify(view, x, k, forms)
    check = send(evidence)
    for (t, j, kind), ref in check.items():
        transcript[t].setdefault("checks", {}).setdefault(str(j+1), {})[kind] = ref
    final = {}
    for t, p in tasks.items():
        for arm in (MAIN if t[0] == "pool" else ("id_no_klan",)):
            fmt, mode = arm.split("_", 1)
            if mode == "plain":
                route = replies = "-" * len(p)
            else:
                row["refs"][arm].append(plans[t])
                route = {"semantic": "S"*len(p), "boundary": "B"*len(p),
                         "permuted": shuffled.get(t)}.get(mode, routes[t])
                if route is None:
                    row["failed"][arm] = "plan"
                    continue
                try:
                    replies = "".join(use(arm, check[t, j, "exposed" if mode == "exposed" else k])
                                      for j, k in enumerate(route))
                except ModelError as e:
                    row["failed"][arm] = "verification_" + str(e)
                    continue
                if mode == "hidden":
                    replies = "?" * len(p)
            transcript[t]["routes"][arm] = route
            final[t, arm] = decide(view, p, fmt, route, replies)
    for (t, arm), ref in send(final).items():
        transcript[t]["judge"][arm] = ref
        try:
            out = use(arm, ref)
            spans = decode(tasks[t], arm.split("_")[0], out)
            results[arm].extend(spans)
        except ValueError as ex:
            row["failed"][arm] = "decision_" + str(ex)
    for arm, spans in results.items():
        if arm not in row["failed"]:
            DocumentTools.from_public(view, spans)
            row["pred"][arm] = [list(s) for s in spans]
    row["calls"] = len(records)
    return row
