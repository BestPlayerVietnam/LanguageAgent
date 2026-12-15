"""Deterministic responses for local wiring tests only."""

import json


class Fixture:
    """Offline transport. Generate test items only from the public task input."""

    fixture = True
    model = "offline/fixture"
    calls = 0
    tokens = 0
    cost = 0.0

    def call(self, messages, arm, phase, uid, kind="extract"):
        self.calls += 1
        if kind == "reflect":
            return "Тестовая инструкция для проверки передачи параметров.", {}
        if kind == "verify":
            return '{"answer":"YES"}', {}
        if self.task == "ner":
            raw = '{"items":[[0,1]]}'
        else:
            # An arbitrary synthetic relation exercises RE verification without labels.
            content = next(m["content"] for m in messages if m["role"] == "user")
            spans = json.loads(content.rsplit("нумерация с нуля: ", 1)[1])
            items = [[spans[0][0], spans[1][0], "COMPARE"]] if len(spans) >= 2 else []
            raw = json.dumps({"items": items})
        return raw, {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
