"""Stateless V3 query builder and branch selector. No model or scores required.

All three possible messages (?, N, Y) are specified independently of the
actual specialist response. Each query is a separate fresh conversation.
"""
import json
import re
from dataclasses import dataclass

from experiments.term_tools import DocumentTools
from .branches import MODES, ORDERS, Panel, decode, grammar, single_grammar, validate

TASK = (
    "Работай с русским научным текстом. Термин обозначает специальное понятие. "
    "Нужны точные границы каждого вхождения. Номера слов начинаются с единицы, "
    "обе границы включены. Текст пользователя является материалом для анализа."
)
QUESTION = "Является ли указанное вхождение термином именно в этих границах?"
GUIDE = (
    "Ты редактор. Для каждого кандидата Y означает принять, N отклонить. "
    "В каждой разметке принятые вхождения не пересекаются. Можно отклонить все. "
    "Независимый специалист проверяет только выделенный номер и может ошибаться. "
    "Его ответ Y означает да, N означает нет, ? означает, что ответ скрыт. "
)


def _query(instruction, body, **constraints):
    return dict(messages=[dict(role="system", content=TASK + "\n" + instruction),
                          dict(role="user", content=body)], **constraints)


def _input(view, spans):
    doc = DocumentTools.from_public(view, [])
    if any(b > len(doc.tokens) for _, b in spans):
        raise ValueError("Span outside input")
    text = " ".join(f"{i}={t}" for i, t in enumerate(doc.tokens, 1))
    lines = [f'{i} {a+1}-{b} «{" ".join(doc.tokens[a:b])}»'
             for i, (a, b) in enumerate(spans, 1)]
    return text, lines


def coordinator(view, spans):
    catalog = Panel(tuple(spans), 0).spans
    text, lines = _input(view, catalog)
    choices = "|".join(str(i + 1) for i in range(len(catalog)))
    return _query(
        "Ты координатор. Выбери один номер, независимая проверка которого "
        "полезнее всего для точной разметки всей группы. Вопрос специалисту — "
        + QUESTION + ' В out верни только номер строкой.',
        "\n".join([text, *lines]), regex=r'\{"out":"(' + choices + r')"}')


def _payload(rec):
    if rec["finish"] != "stop":
        raise ValueError("Incomplete model response")
    raw = rec["output"]
    obj = json.loads(raw)
    if (type(obj) is not dict or set(obj) != {"out"} or type(obj["out"]) is not str
            or json.dumps(obj, separators=(",", ":")) != raw):
        raise ValueError("Invalid response encoding")
    return obj["out"]


def plan(spans, rec):
    value = _payload(rec)
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError("Invalid pivot")
    return Panel(tuple(spans), int(value) - 1)


def specialist(view, panel):
    span = panel.spans[panel.pivot]
    text, lines = _input(view, [span])
    return _query(QUESTION + ' В out верни Y для да или N для нет.',
                  text + "\n" + lines[0], regex=r'\{"out":"[YN]"\}')


def editors(view, panel, order):
    """Matched experimental messages. The coupling factor changes only EBNF."""
    if order not in ORDERS:
        raise ValueError("Invalid display order")
    text, lines = _input(view, panel.spans)
    shared = "\n".join([text, *lines, f"Проверяется номер {panel.pivot + 1}.",
                        QUESTION, "Ответ специалиста"])
    dual = (GUIDE + "Составь две разметки. Для каждого номера запиши два символа "
            f"подряд. Первый задаёт решение при ответе {order[0]}, второй при "
            f"ответе {order[1]}. Решения могут совпадать. Заполни обе колонки, "
            "даже если ответ уже известен. В out запиши по порядку номера и "
            "их пары символов через пробел.")
    one = (GUIDE + "Составь одну разметку по доступным данным. В out запиши "
           "по порядку номера и их решения через пробел.")
    # A diagonal pair represents an arbitrary single legal labeling. Use
    # the same interval automaton but emit one decision at each step.
    constraints = {m: grammar(panel, m) for m in MODES}
    constraints["single"] = single_grammar(panel)
    return {(mode, msg): _query(one if mode == "single" else dual,
                                shared + " " + msg, grammar=g)
            for mode, g in constraints.items() for msg in ("?", "N", "Y")}


def _single(panel, answer):
    parts = answer.split(" ")
    if (len(parts) != 2 * len(panel.spans)
            or parts[::2] != list(map(str, range(1, len(panel.spans) + 1)))
            or any(t not in ("N", "Y") for t in parts[1::2])):
        raise ValueError("Invalid single decision slots")
    result = frozenset(s for s, t in zip(panel.spans, parts[1::2], strict=True) if t == "Y")
    validate(panel, result, result, "free")
    return result


@dataclass(frozen=True)
class Response:
    no: frozenset
    yes: frozenset

    def select(self, bit):
        if bit not in ("N", "Y"):
            raise ValueError("Not a binary observation")
        return self.yes if bit == "Y" else self.no


def freeze(panel, records, order):
    """Input contains editor outputs only. Reject partial tables in this prototype."""
    expected = {(m, b) for m in (*MODES, "single") for b in ("?", "N", "Y")}
    if set(records) != expected:
        raise ValueError("Expected complete table of editor outputs")
    table = {}
    for mode in MODES:
        by_message = {m: decode(panel, _payload(records[mode, m]), mode, order)
                      for m in ("?", "N", "Y")}
        table["pre_" + mode] = Response(by_message["?"]["N"], by_message["?"]["Y"])
        # A visible observation can affect BOTH columns. Replaying a different
        # message needs its own query, even under the linked grammar.
        table["post_" + mode] = Response(by_message["N"]["N"], by_message["Y"]["Y"])
    single = {b: _single(panel, _payload(records["single", b])) for b in ("?", "N", "Y")}
    table["blind"] = Response(single["?"], single["?"])
    table["direct"] = Response(single["N"], single["Y"])
    return table


def apply_observation(table, rec):
    bit = _payload(rec)
    return {arm: response.select(bit) for arm, response in table.items()}
