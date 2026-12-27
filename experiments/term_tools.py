"""Document-scoped observations for the local term-boundary study.

All spans are zero-based, half-open token intervals. The caller supplies one
public document and one immutable first prediction. No gold or other documents
are accepted. Tool responses are observations, never automatic corrections.
"""

from dataclasses import dataclass
from pathlib import Path

from languageagent.klan import klan_batch

Span = tuple[int, int]
SKILLS = Path(__file__).parent / "roles" / "skills"
ALLOWED_SKILLS = ("span_annotation", "annotation_consistency", "russian_morphology")


def _span(pair, length):
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError("Expected a token interval")
    a, b = pair
    if type(a) is not int or type(b) is not int or not 0 <= a < b <= length:
        raise ValueError("Invalid token interval")
    return a, b


def _overlap(x, y):
    return x[0] < y[1] and y[0] < x[1]


@dataclass(frozen=True)
class DocumentTools:
    uid: str
    tokens: tuple[str, ...]
    draft: tuple[Span, ...]

    def __post_init__(self):
        if type(self.uid) is not str or not self.uid:
            raise ValueError("Missing document ID")
        if not isinstance(self.tokens, (tuple, list)) or not self.tokens:
            raise ValueError("Expected a nonempty token sequence")
        if any(type(t) is not str or not t for t in self.tokens):
            raise ValueError("Invalid token")
        object.__setattr__(self, "tokens", tuple(self.tokens))
        spans = tuple(_span(p, len(self.tokens)) for p in self.draft)
        if any(x[1] > y[0] for x, y in zip(spans, spans[1:])):
            raise ValueError("Draft must be in document order without overlaps")
        object.__setattr__(self, "draft", spans)

    @classmethod
    def from_public(cls, view, draft):
        if set(view) != {"id", "tokens"}:
            raise ValueError("Only public ID and tokens are allowed")
        return cls(view["id"], view["tokens"], draft)

    def _selection(self, indices):
        ids = tuple(indices)
        if any(type(i) is not int or not 0 <= i < len(self.draft) for i in ids):
            raise ValueError("No such draft mention")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate mention ID")
        return sorted(ids)

    def concordance(self, indices):
        """Return every exact repetition, including overlaps and missed occurrences.

        Inspired by Wei & Li (EMNLP 2023, §3.3). Only literal token-sequence
        matching and links to the draft are used, without trained embeddings.
        """
        rows = []
        for i in self._selection(indices):
            a, b = self.draft[i]
            key = self.tokens[a:b]
            matches = []
            for start in range(len(self.tokens) - len(key) + 1):
                end = start + len(key)
                if self.tokens[start:end] == key:
                    hits = [
                        j for j, p in enumerate(self.draft) if _overlap(p, (start, end))
                    ]
                    matches.append({"span": (start, end), "draft_ids": hits})
            rows.append({"id": i, "occurrences": matches})
        return rows

    def klan(self, indices, executable):
        """A single batch query. Return all overlaps and record alignment failures."""
        selected = self._selection(indices)
        if not selected:
            return {"rows": [], "audit": {"called": False}}
        view = {"id": self.uid, "tokens": list(self.tokens)}
        groups, metadata = klan_batch(executable, [view])
        rows = self.phrase_rows(selected, groups[self.uid]["phrase"])
        return {"rows": rows, "audit": {**metadata, "called": True}}

    def phrase_rows(self, indices, intervals):
        """Same projection for a live call and a verified local KLAN cache."""
        selected = self._selection(indices)
        phrases = sorted(_span(x, len(self.tokens)) for x in intervals)
        return [
            {"id": i, "phrases": [p for p in phrases if _overlap(p, self.draft[i])]}
            for i in selected
        ]

    @staticmethod
    def skill(name):
        if name not in ALLOWED_SKILLS:
            raise ValueError("Unknown skill")
        raw = (SKILLS / name / "SKILL.md").read_text(encoding="utf-8")
        header, marker, body = raw.partition("\n---\n")
        if not marker or "type: instruction" not in header.splitlines() or not body.strip():
            raise ValueError("Malformed skill")
        return body.strip()
