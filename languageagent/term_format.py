"""Compact transport for exact, unbounded lists of integer span pairs."""

import json
import re

INTEGER = r"-?(0|[1-9][0-9]*)"
PAIR = rf"\[{INTEGER},{INTEGER}\]"
SPAN_PATTERN = rf"^\[({PAIR}(,{PAIR})*)?\]$"
SPAN_OPS = ("extract", "correct")
COMPACT = (
    "Верни компактный JSON одной строкой. Вне строк JSON не используй пробелы, "
    "табуляцию и переводы строк."
)
SPAN_ENCODING = (
    " При передаче закодируй массив пар целых чисел в поле items как строку JSON "
    'без пробелов. Пустой список передаётся как {"items":"[]"}.'
)


def wire_messages(messages, kind):
    """Keep the procedure's input untouched, including native control messages."""
    if kind == "reflect":
        return messages
    suffix = COMPACT + (SPAN_ENCODING if kind in SPAN_OPS else "")
    if messages and messages[0]["role"] == "system":
        first = dict(messages[0], content=messages[0]["content"] + "\n" + suffix)
        return [first, *messages[1:]]
    return [{"role": "system", "content": suffix}, *messages]


def decode_spans(content):
    """Unwrap only an entire well-formed list. Never salvage a partial generation."""
    try:
        envelope = json.loads(content)
    except ValueError:
        return content
    if not isinstance(envelope, dict) or set(envelope) != {"items"}:
        return content
    spans = envelope["items"]
    if not isinstance(spans, str) or not re.fullmatch(SPAN_PATTERN, spans):
        return content
    return '{"items":' + spans + "}"
