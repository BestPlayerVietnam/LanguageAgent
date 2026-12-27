from typing import Any

from .types import CandidateSet, Mention, Span


def _next_aug_index(span_ids: Any) -> int:
    max_idx = 0
    for sid in span_ids:
        sid_s = str(sid)
        if sid_s.startswith("aug_"):
            tail = sid_s.removeprefix("aug_")
            if tail.isdigit():
                max_idx = max(max_idx, int(tail))
    return max_idx + 1


def _merge_candidate_set_with_mentions(
    candidate_set: CandidateSet,
    mentions: list[Mention],
) -> list[str]:
    by_offsets = {(span.start, span.end): sid for sid, span in candidate_set.spans.items()}
    next_idx = _next_aug_index(candidate_set.spans.keys())
    added_ids: list[str] = []
    for mention in mentions:
        key = (mention.span.start, mention.span.end)
        if key in by_offsets:
            continue
        span_id = f"sp_seed_{next_idx:04d}"
        while span_id in candidate_set.spans:
            next_idx += 1
            span_id = f"sp_seed_{next_idx:04d}"
        candidate_set.spans[span_id] = Span(
            text=mention.span.text,
            start=mention.span.start,
            end=mention.span.end,
            provenance={"source": "direct_seed", "mention_span_id": mention.span_id},
        )
        by_offsets[key] = span_id
        added_ids.append(span_id)
        next_idx += 1
    candidate_set.has_entity = bool(candidate_set.spans)
    return added_ids


def _mentions_to_candidate(mentions: list[Mention]):
    from .types import CandidateSet

    return CandidateSet(has_entity=bool(mentions), spans={m.span_id: m.span for m in mentions})


def _mention_payload(mention: Mention, source: str) -> dict[str, Any]:
    return {
        "source": source,
        "span_id": mention.span_id,
        "text": mention.span.text,
        "start": mention.span.start,
        "end": mention.span.end,
        "ent_type": mention.ent_type,
        "confidence": mention.confidence,
        "evidence": [
            {"quote": ev.quote, "start": ev.start, "end": ev.end} for ev in mention.evidence
        ],
        "rationale": mention.rationale,
    }
