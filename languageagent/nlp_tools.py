"""Local Russian NLP tools with lossless coordinates and an allowlisted JSON API."""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

SCHEMA = "languageagent-nlp-tools/1"


class NLPToolError(ValueError):
    """An invalid request or an inconsistent backend coordinate."""


def _check_tokens(tokens):
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
        raise NLPToolError("tokens must be a sequence of strings")
    if any(
        not isinstance(token, str) or not token or token.strip() != token
        for token in tokens
    ):
        raise NLPToolError(
            "tokens must be nonempty strings without leading or trailing whitespace"
        )


def _align(text, tokens):
    """Match surfaces at the current cursor, with whitespace as the only separator."""
    cursor = 0
    spans = []
    for index, token in enumerate(tokens):
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith(token, cursor):
            raise NLPToolError(
                f"token {index} does not match text at code-point offset {cursor}"
            )
        stop = cursor + len(token)
        spans.append((cursor, stop))
        cursor = stop
    if text[cursor:].strip():
        raise NLPToolError("tokens do not cover the non-whitespace suffix of text")
    return spans


@dataclass
class _Layout:
    text: str
    source: str
    spans: list[tuple[int, int]]
    utf8: list[int]
    starts: dict[int, int]
    ends: dict[int, int]

    @classmethod
    def build(cls, text, tokens):
        if text is not None and not isinstance(text, str):
            raise NLPToolError("text must be a string")
        if tokens is None:
            if text is None:
                raise NLPToolError("supply text or tokens")
            from razdel import tokenize

            spans = [(item.start, item.stop) for item in tokenize(text)]
            source = "razdel"
        else:
            _check_tokens(tokens)
            source = (
                "tokens_with_original_text"
                if text is not None
                else "space_joined_tokens"
            )
            text = " ".join(tokens) if text is None else text
            spans = _align(text, tokens)

        utf8 = [0]
        for character in text:
            utf8.append(utf8[-1] + len(character.encode("utf-8")))
        return cls(
            text,
            source,
            spans,
            utf8,
            {start: index for index, (start, _) in enumerate(spans)},
            {end: index + 1 for index, (_, end) in enumerate(spans)},
        )

    def span(self, start, end):
        if not 0 <= start < end <= len(self.text):
            raise NLPToolError("backend returned an invalid span")
        return {
            "surface": self.text[start:end],
            "start": start,
            "end": end,
            "byte_start": self.utf8[start],
            "byte_end": self.utf8[end],
        }

    def projected_span(self, start, end):
        left, right = self.starts.get(start), self.ends.get(end)
        if left is None or right is None or left >= right:
            left = right = None
        return {**self.span(start, end), "token_start": left, "token_end": right}

    def response(self, tool, backend):
        return {
            "schema": SCHEMA,
            "tool": tool,
            "backend": backend,
            "offset_unit": "unicode_codepoints",
            "byte_offset_unit": "utf8_bytes",
            "coordinate_source": self.source,
            "tokens": [
                {"token_index": index, **self.span(a, b)}
                for index, (a, b) in enumerate(self.spans)
            ],
        }


@lru_cache(maxsize=1)
def _embedding():
    from natasha import NewsEmbedding

    return NewsEmbedding()


@lru_cache(maxsize=1)
def _syntax_parser():
    from natasha import NewsSyntaxParser

    return NewsSyntaxParser(_embedding())


@lru_cache(maxsize=1)
def _entity_tagger():
    from natasha import NewsNERTagger

    return NewsNERTagger(_embedding())


@lru_cache(maxsize=1)
def _date_extractor():
    from natasha import DatesExtractor, MorphVocab

    return DatesExtractor(MorphVocab())


def _sentence_ranges(layout):
    from razdel import sentenize

    sentences = []
    next_index = 0
    for sentence in sentenize(layout.text):
        span = layout.projected_span(sentence.start, sentence.stop)
        left, right = span["token_start"], span["token_end"]
        if left is None or right is None or left != next_index:
            raise NLPToolError(
                "Razdel sentence boundaries do not align with the supplied tokens"
            )
        sentences.append({"sentence_index": len(sentences), **span})
        next_index = right
    if next_index != len(layout.spans):
        raise NLPToolError("Razdel sentences do not cover the supplied tokens")
    return sentences


def russian_dependencies(
    *, text: str | None = None, tokens: Sequence[str] | None = None
) -> dict:
    """Parse Russian dependency arcs on CPU using Slovnet news weights."""
    layout = _Layout.build(text, tokens)
    result = layout.response(
        "russian_dependencies", "Natasha NewsSyntaxParser / Slovnet news"
    )
    sentences = _sentence_ranges(layout) if layout.spans else []
    dependencies = []
    for sentence in sentences:
        left = sentence["token_start"]
        right = sentence["token_end"]
        input_words = [row["surface"] for row in result["tokens"][left:right]]
        parsed = _syntax_parser()(input_words).tokens
        if len(parsed) != len(input_words):
            raise NLPToolError("Slovnet changed the number of input tokens")
        for local_index, (row, word) in enumerate(
            zip(parsed, input_words, strict=True), 1
        ):
            head = int(row.head_id)
            if (
                int(row.id) != local_index
                or row.text != word
                or not 0 <= head <= len(input_words)
            ):
                raise NLPToolError("Slovnet returned an invalid token or head index")
            dependencies.append(
                {
                    "dependent": left + local_index - 1,
                    "head": left + head - 1 if head else None,
                    "relation": row.rel,
                    "sentence_index": sentence["sentence_index"],
                }
            )
    return {**result, "sentences": sentences, "dependencies": dependencies}


def russian_entities(
    *, text: str | None = None, tokens: Sequence[str] | None = None
) -> dict:
    """Recognize flat PER, ORG and LOC spans with Slovnet news weights."""
    layout = _Layout.build(text, tokens)
    result = layout.response("russian_entities", "Natasha NewsNERTagger / Slovnet news")
    entities = []
    if layout.spans:
        markup = _entity_tagger()(layout.text)
        for item in markup.spans:
            if item.type not in ("PER", "ORG", "LOC"):
                raise NLPToolError(f"Unsupported Slovnet entity label {item.type!r}")
            entities.append(
                {"label": item.type, **layout.projected_span(item.start, item.stop)}
            )
    return {**result, "entities": entities}


def russian_dates(
    *, text: str | None = None, tokens: Sequence[str] | None = None
) -> dict:
    """Extract date components with Natasha's published date grammar on Yargy."""
    layout = _Layout.build(text, tokens)
    result = layout.response("russian_dates", "Natasha DatesExtractor / Yargy")
    dates = []
    if layout.spans:
        for match in _date_extractor()(layout.text):
            fact = match.fact
            year, month, day = fact.year, fact.month, fact.day
            iso, valid = None, None
            if all(part is not None for part in (year, month, day)):
                try:
                    iso = date(year, month, day).isoformat()
                    valid = True
                except ValueError:
                    valid = False
            dates.append(
                {
                    **layout.projected_span(match.start, match.stop),
                    "year": year,
                    "month": month,
                    "day": day,
                    "iso": iso,
                    "calendar_valid": valid,
                }
            )
    return {**result, "dates": dates}


TOOLS = {
    "russian_dependencies": russian_dependencies,
    "russian_entities": russian_entities,
    "russian_dates": russian_dates,
}


def dispatch(name: str, payload: Mapping) -> dict:
    """Call only a registered local tool, with no document labels or file paths."""
    if not isinstance(name, str) or name not in TOOLS:
        raise NLPToolError(f"Unknown tool {name!r}")
    if not isinstance(payload, Mapping) or not set(payload) <= {"text", "tokens"}:
        raise NLPToolError("request accepts only text and tokens")
    return TOOLS[name](**payload)


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise NLPToolError(f"Duplicate JSON field {key!r}")
        result[key] = value
    return result


def _run_cli_item(tool, raw):
    response = dispatch(tool, json.loads(raw, object_pairs_hook=_unique_fields))
    payload = json.dumps(
        response, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    sys.stdout.buffer.write((payload + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=tuple(TOOLS))
    parser.add_argument(
        "--jsonl", action="store_true", help="stream one request and response per line"
    )
    args = parser.parse_args(argv)
    number = 0
    try:
        requests = sys.stdin.buffer if args.jsonl else (sys.stdin.buffer.read(),)
        for number, raw in enumerate(requests, 1):
            _run_cli_item(args.tool, raw)
    except ImportError as exc:
        parser.exit(
            2,
            f"Local NLP dependencies are unavailable. Install requirements-tools.lock. {exc}\n",
        )
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Request {number}: {exc}\n")


if __name__ == "__main__":
    main()
