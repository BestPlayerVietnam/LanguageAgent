"""Run the upstream Ouroboros turn loop with a closed tool registry and an injected transport."""

import json
import queue
import subprocess
import sys
import tempfile
from pathlib import Path

from .checkout import git_environment
from .task import diagnose, gold, parse, prompt, public, score

UPSTREAM = "37ee1f9d18b22e3f33eb8d21a028c3eb828c512a"


def load_loop(repo):
    repo = Path(repo).resolve()
    rev = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, env=git_environment()
    ).strip()
    if rev != UPSTREAM or subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--", "ouroboros"],
        env=git_environment(),
    ):
        raise RuntimeError("Unexpected Ouroboros revision or local source changes")
    sys.path.insert(0, str(repo))
    import ouroboros.loop
    from ouroboros.loop import run_llm_loop
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.registry_core import _ToolCatalog

    if Path(ouroboros.loop.__file__).resolve().parent.parent != repo:
        raise RuntimeError("Wrong Ouroboros import")

    class Closed(ToolRegistry):
        def _load_modules(self):
            return _ToolCatalog([])

        def schemas(self, *args, **kwargs):
            return []

        def execute(self, *args, **kwargs):
            raise RuntimeError("No external tools in the control")

        execute_result = execute

    def run(messages, send, model, *, task_id=None):
        class Transport:
            failure = None
            sent = False

            def default_model(self):
                return model

            def chat(self, **kwargs):
                # No implicit model substitution or uncounted retries.
                if self.sent or kwargs.get("tools"):
                    raise RuntimeError("Unexpected loop retry or tool request")
                self.sent = True
                clean = []
                for row in kwargs["messages"]:
                    source = row.get("_host_context_kind")
                    if source not in (
                        None,
                        "ouroboros_context_facts",
                        "ouroboros_roster_snapshot",
                    ):
                        raise RuntimeError("Unknown host context")
                    content = row["content"]
                    if source and (
                        ":\\" in content or "/Users/" in content or "sk-or-" in content
                    ):
                        raise RuntimeError("Unexpected local context")
                    clean.append({"role": row["role"], "content": content})
                try:
                    raw, usage = send(clean)
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    subprocess.SubprocessError,
                ) as error:
                    self.failure = error
                    # Return to the parent loop, then propagate once without an upstream retry.
                    return {"role": "assistant", "content": "API error"}, {}
                return {"role": "assistant", "content": raw or " "}, usage

        with tempfile.TemporaryDirectory(prefix="la-") as folder:
            root = Path(folder)
            transport = Transport()
            answer, _, _ = run_llm_loop(
                messages=messages,
                tools=Closed(repo_dir=root, drive_root=root),
                llm=transport,
                drive_logs=root,
                emit_progress=lambda *args, **kwargs: None,
                incoming_messages=queue.Queue(),
                task_id=task_id or root.name,
                drive_root=root,
            )
            if transport.failure:
                raise transport.failure
            if not transport.sent:
                raise RuntimeError("Ouroboros returned without a model call")
            return answer

    return run


def log(path, event):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


class Engine:
    """Published extraction -> individual binary verification, no candidate ranking."""

    def __init__(self, api, loop, task, folder):
        self.api, self.loop, self.task, self.folder = api, loop, task, folder

    def predict(self, arm, phase, plan, view):
        from .verification import decision, question

        def invoke(messages, kind):
            def send(ms):
                return self.api.call(ms, arm, phase, view["id"], kind)

            if arm in ("llm", "gepa", "one_edit"):
                return send(messages)[0]
            return self.loop(messages, send, self.api.model)

        raw = invoke(prompt(view, self.task, plan), "extract")
        candidate, bad = parse(raw, view, self.task, plan["format"])
        predicted = []
        checks = []
        if "verifier" in plan:
            for item in candidate:
                request = question(self.task, view, item, plan["verifier"])
                answer = invoke(request, "verify")
                keep = decision(answer)
                checks.append({"candidate": item, "answer": answer, "keep": keep})
                if keep:
                    predicted.append(item)
        else:
            predicted = list(candidate)
        return {
            "id": view["id"],
            "output": predicted,
            "initial": candidate,
            "invalid": bad,
            "raw": raw,
            "checks": checks,
        }

    def evaluate(self, arm, phase, plan, docs):
        rows = []
        for doc in docs:
            row = self.predict(arm, phase, plan, public(doc, self.task))
            expected = gold(doc, self.task)
            row["score"] = score(expected, row["output"], row["invalid"])
            row["before"] = score(expected, row["initial"], row["invalid"])
            row["errors"] = diagnose(expected, row["output"], row["invalid"])
            rows.append(row)
            log(
                self.folder / "predictions.jsonl",
                dict(arm=arm, phase=phase, plan=plan, **row),
            )
        return rows
