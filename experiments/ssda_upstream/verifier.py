from __future__ import annotations

from dataclasses import replace
from typing import Any

from .schema import SchemaDefinition
from .types import Mention, UsageCost, is_strict_substring, is_valid_offsets
LLMClient = PromptManager = Any


class Verifier:
    def __init__(
        self,
        llm_client: LLMClient,
        prompt_manager: PromptManager,
        use_llm: bool = False,
        strict_drop_invalid: bool = True,
    ):
        self.llm_client = llm_client
        self.prompt_manager = prompt_manager
        if use_llm:
            raise ValueError("Offline verifier only")
        self.use_llm = False
        self.strict_drop_invalid = strict_drop_invalid

    def verify_mentions(
        self,
        text: str,
        mentions: list[Mention],
        schema: SchemaDefinition,
    ) -> tuple[list[Mention], dict[str, Any], UsageCost]:
        valid_types = set(schema.entity_type_names)
        verified: list[Mention] = []
        report_items: list[dict[str, Any]] = []
        usage = UsageCost()

        for m in mentions:
            reasons: list[str] = []

            if not is_valid_offsets(text, m.span.start, m.span.end):
                reasons.append("invalid_offsets")
            if m.ent_type not in valid_types:
                reasons.append("invalid_ent_type")
            if not m.evidence:
                reasons.append("missing_evidence")
            else:
                for ev in m.evidence:
                    if not is_strict_substring(text, ev.quote, ev.start, ev.end):
                        reasons.append("invalid_evidence_substring")
                        break

            llm_adjustment = None
            llm_pass = True
            if self.use_llm:
                llm_pass, llm_adjustment, llm_reason, llm_usage = self._llm_verify(text, m, schema)
                usage.calls += llm_usage.calls
                usage.prompt_tokens = _sum_opt(usage.prompt_tokens, llm_usage.prompt_tokens)
                usage.completion_tokens = _sum_opt(
                    usage.completion_tokens, llm_usage.completion_tokens
                )
                usage.total_tokens = _sum_opt(usage.total_tokens, llm_usage.total_tokens)
                usage.latency_ms.extend(llm_usage.latency_ms)
                if not llm_pass:
                    reasons.append(f"llm_fail:{llm_reason}")

            passed = len(reasons) == 0 and llm_pass
            adjusted = m
            if llm_adjustment is not None:
                adjusted = replace(adjusted, confidence=max(0.0, min(1.0, llm_adjustment)))

            if passed or not self.strict_drop_invalid:
                if not passed:
                    adjusted = replace(adjusted, confidence=min(adjusted.confidence, 0.2))
                verified.append(adjusted)

            report_items.append(
                {
                    "span_id": m.span_id,
                    "passed": passed,
                    "reasons": reasons,
                    "confidence_before": m.confidence,
                    "confidence_after": adjusted.confidence,
                }
            )

        pass_rate = (
            (sum(1 for x in report_items if x["passed"]) / len(report_items))
            if report_items
            else 1.0
        )
        report = {
            "num_input": len(mentions),
            "num_output": len(verified),
            "pass_rate": pass_rate,
            "items": report_items,
        }
        return verified, report, usage
