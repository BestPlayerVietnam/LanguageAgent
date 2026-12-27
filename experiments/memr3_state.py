"""State operations from mbzuai-ai4bio/memr3, commit 423fc5df46c7bc38a07c63b15b1cbc85dd8a75e2.

MIT License

Copyright (c) 2025-2026 The MemR3 Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from typing import Any, List

MemoryState = dict


class BaseMemR3Manager:
    @staticmethod
    def _normalize_evidence(evidence: Any) -> List[str]:
        if evidence is None:
            return []
        if isinstance(evidence, list):
            normalized: List[str] = []
            for item in evidence:
                if item is None:
                    continue
                text = str(item).strip()
                if text:
                    normalized.append(text)
            return normalized
        if isinstance(evidence, str):
            text = evidence.strip()
            return [text] if text else []
        text = str(evidence).strip()
        return [text] if text else []

    @staticmethod
    def _append_evidence_gap_snapshot(state: MemoryState, iteration: int, decision: str) -> None:
        tracker = state.setdefault("evidence_gap_tracker", [])
        evidence_snapshot = BaseMemR3Manager._normalize_evidence(state.get("evidence"))
        snapshot = {
            "iteration": iteration,
            "decision": decision,
            "evidence": evidence_snapshot,
            "gaps": state.get("gaps"),
        }
        tracker.append(snapshot)
