"""A pinned Ouroboros tool loop with a host-scheduled language workflow."""

import importlib
import json
import os
import queue
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .engine import UPSTREAM
from .evidence import SOURCES, augment, fingerprint, parse_route, route_question
from .klan import klan_batch
from .revision import SAMPLE_KINDS, SAMPLES, consensus, correction, critique, review
from .task import parse, prompt
from .upstream_revision import (
    CRITIC_COMMIT,
    SC_COMMIT,
    CriticSession,
    require_sc_source,
)
from .verification import decision, question


@dataclass(frozen=True)
class WorkflowGraph:
    verify: bool = False
    inspect_klan: bool = False

    sources: tuple[str, ...] = ()
    routed: bool = False
    visible: bool = True
    method: str = "single"

    def __post_init__(self):
        if (
            self.method not in ("single", "consensus", "critic")
            or type(self.sources) is not tuple
            or any(type(s) is not str or s not in SOURCES for s in self.sources)
            or len(set(self.sources)) != len(self.sources)
            or type(self.routed) is not bool
            or type(self.visible) is not bool
            or (not self.sources and (self.routed or not self.visible))
        ):
            raise ValueError("Unsupported observation graph")
        if type(self.verify) is not bool or type(self.inspect_klan) is not bool:
            raise ValueError("Workflow flags must be boolean")

    def as_dict(self):
        nodes = (
            [{"id": "route", "tool": "la_route", "after": []}] if self.routed else []
        )
        for source in self.sources:
            nodes.append(
                {
                    "id": source,
                    "tool": "la_" + source,
                    "after": ["route"] if self.routed else [],
                    **({"if_route": source} if self.routed else {}),
                }
            )
        terminal = "extract"
        if self.method == "critic":
            nodes.insert(0, {"id": "draft", "tool": "la_draft", "after": []})
            for node in nodes[1:]:
                if not node["after"]:
                    node["after"] = ["draft"]
            nodes.append(
                {
                    "id": "critique",
                    "tool": "la_critique",
                    "after": ["draft", *self.sources],
                }
            )
            nodes.append(
                {
                    "id": "extract",
                    "tool": "la_correct",
                    "after": ["critique"],
                    "if_incorrect": True,
                    "else": "draft.items",
                }
            )
        elif self.method == "consensus":
            nodes.append(
                {
                    "id": "samples",
                    "tool": "la_sample",
                    "after": list(self.sources),
                    "repeat": SAMPLES,
                }
            )
            nodes.append(
                {"id": "extract", "tool": "la_consensus", "after": ["samples"]}
            )
        else:
            nodes.append(
                {"id": "extract", "tool": "la_extract", "after": list(self.sources)}
            )
        if self.verify:
            nodes.append(
                {
                    "id": "verify",
                    "tool": "la_verify_candidate",
                    "after": ["extract"],
                    "foreach": "extract.items",
                }
            )
            terminal = "verify"
        if self.inspect_klan:
            nodes.append(
                {
                    "id": "diagnostic",
                    "tool": "la_inspect_klan",
                    "after": [terminal],
                }
            )
        return {
            "version": 3 if self.method != "single" else 2 if self.sources else 1,
            **({"method": self.method} if self.method != "single" else {}),
            "scheduler": "routed" if self.routed else "fixed",
            **(
                {"sources": list(self.sources), "visible": self.visible}
                if self.sources
                else {}
            ),
            "nodes": nodes,
            "output": "verify.accepted" if self.verify else "extract.items",
        }

    @classmethod
    def from_dict(cls, value):
        """Load the closed graph schema without resolving names from user input."""
        if type(value) is dict and type(value.get("version")) is int:
            for verify in (False, True):
                for inspect_klan in (False, True):
                    sources = value.get("sources", [])
                    if type(sources) is not list:
                        raise ValueError("Expected a source list")
                    graph = cls(
                        verify,
                        inspect_klan,
                        tuple(sources),
                        value.get("scheduler") == "routed",
                        value.get("visible", True),
                        value.get("method", "single"),
                    )
                    if value == graph.as_dict():
                        return graph
        raise ValueError("Unsupported workflow specification")


def graph_for(verify=False, inspect_klan=False):
    return WorkflowGraph(verify, inspect_klan)


def _view(task, value):
    if task not in ("ner", "re"):
        raise ValueError("Unknown task")
    expected = {"id", "tokens"} | ({"terms"} if task == "re" else set())
    if set(value) != expected:
        raise ValueError("The workflow requires a public document view")
    if not isinstance(value["id"], str) or not isinstance(
        value["tokens"], (list, tuple)
    ):
        raise TypeError("Invalid public document")
    if any(not isinstance(token, str) or not token for token in value["tokens"]):
        raise ValueError("Invalid public tokens")
    view = {"id": value["id"], "tokens": list(value["tokens"])}
    if task == "re":
        size = len(view["tokens"])
        if not isinstance(value["terms"], (list, tuple)) or any(
            not isinstance(span, (list, tuple))
            or len(span) != 2
            or any(type(index) is not int for index in span)
            or not 0 <= span[0] < span[1] <= size
            for span in value["terms"]
        ):
            raise ValueError("Invalid public RE arguments")
        view["terms"] = [list(span) for span in value["terms"]]
    return view


def _plan(graph, task, value):
    result = {key: value[key] for key in ("instruction", "format")}
    if not isinstance(result["instruction"], str) or not result["instruction"]:
        raise ValueError("Expected an extraction instruction")
    if result["format"] not in (
        {"span", "length"} if task == "ner" else {"span", "triple"}
    ):
        raise ValueError("Unsupported extraction output format")
    if graph.verify:
        result["verifier"] = value["verifier"]
        if not isinstance(result["verifier"], str) or not result["verifier"]:
            raise ValueError("Expected a verification instruction")
    return result


class _State:
    def __init__(self, graph, task, plan, view, send, klan_cli, observe):
        self.observe = observe
        self.observations = {}
        self.selected = None if graph.routed else graph.sources
        self.graph, self.task, self.plan, self.view = graph, task, plan, view
        self.send, self.klan_cli = send, klan_cli
        self.row = {
            "id": view["id"],
            "output": [],
            "initial": [],
            "invalid": 0,
            "raw": None,
            "checks": [],
            "workflow": graph.as_dict(),
            "operations": [],
            "usage": [],
        }
        self.failure = None
        self.pending = None
        self.terminal_sent = False
        self.diagnostic_done = False

    def next_call(self):
        if self.graph.method == "critic" and "draft" not in self.row:
            return "la_draft", {}
        if self.selected is None:
            return "la_route", {}
        for source in self.selected:
            if source not in self.observations:
                return "la_" + source, {}
        if self.row["raw"] is None:
            if self.graph.method == "critic":
                return ("la_correct" if "critique" in self.row else "la_critique"), {}
            if self.graph.method == "consensus":
                return (
                    "la_sample"
                    if len(self.row.get("samples", [])) < SAMPLES
                    else "la_consensus"
                ), {}
            return "la_extract", {}
        index = len(self.row["checks"])
        if self.graph.verify and index < len(self.row["initial"]):
            return "la_verify_candidate", {"index": index}
        if self.graph.inspect_klan and not self.diagnostic_done:
            return "la_inspect_klan", {}
        return None

    def invoke(self, messages, kind):
        answer, usage = self.send(messages, kind)
        if not isinstance(answer, str) or not isinstance(usage, dict):
            raise TypeError("The language-model transport must return (str, dict)")
        clean_usage = json.loads(json.dumps(usage, allow_nan=False))
        self.row["usage"].append({**clean_usage, "kind": kind})
        return answer

    def shown(self):
        shown = self.observations if self.graph.visible else {}
        if self.graph.sources:
            self.row["delivered"] = {k: fingerprint(v) for k, v in shown.items()}
        return shown

    def generated(self, request, kind):
        return self.parsed(self.invoke(request, kind))

    def parsed(self, raw):
        candidates, bad = parse(raw, self.view, self.task, self.plan["format"])
        return {
            "raw": raw,
            "items": [list(item) for item in candidates],
            "invalid": bad,
        }

    def finish(self, detail):
        self.row.update(
            raw=detail["raw"], initial=detail["items"], invalid=detail["invalid"]
        )
        if not self.graph.verify:
            self.row["output"] = list(detail["items"])

    def execute(self, name, arguments):
        """Enter only the one operation issued by the local scheduler."""
        if (name, arguments) != self.pending or self.failure or self.terminal_sent:
            raise RuntimeError("Tool call outside the scheduled graph")
        if name == "la_route":
            raw = self.invoke(
                route_question(self.view, self.plan, self.graph.sources), "route"
            )
            choice, valid = parse_route(raw, self.graph.sources)
            self.selected = () if choice == "none" else (choice,)
            detail = {"raw": raw, "selected": choice, "valid": valid}
            self.row["routing"] = detail
        elif name[3:] in SOURCES:
            source = name[3:]
            result = self.observe(source, self.view)
            self.observations[source] = result
            detail = {
                "observation": result,
                "sha256": fingerprint(result),
                "visible": self.graph.visible,
            }
        elif name == "la_draft":
            detail = self.generated(prompt(self.view, self.task, self.plan), "extract")
            self.row["request_sha256"] = fingerprint(
                prompt(self.view, self.task, self.plan)
            )
            self.row["draft"] = detail
        elif name == "la_critique":
            self.critic_session = CriticSession(
                prompt(self.view, self.task, self.plan),
                self.row["draft"]["raw"],
                self.shown(),
            )
            request = critique(self.critic_session)
            self.row["critique_sha256"] = fingerprint(request)
            detail = review(self.invoke(request, "critique"))
            self.row["critique"] = detail
            self.row["revision_source"] = {
                "commit": CRITIC_COMMIT,
                "function": "critic_iter",
            }
            accepted = self.critic_session.assess(detail)
            if accepted is not None:
                self.finish(self.parsed(accepted))
        elif name == "la_correct":
            request = correction(self.view, self.task, self.plan, self.critic_session)
            raw = self.critic_session.revise(self.invoke(request, "correct"))
            detail = self.parsed(raw)
            self.finish(detail)
        elif name in ("la_sample", "la_extract"):
            request = augment(prompt(self.view, self.task, self.plan), self.shown())
            self.row["request_sha256"] = fingerprint(request)
            if name == "la_sample":
                samples = self.row.setdefault("samples", [])
                detail = self.generated(request, SAMPLE_KINDS[len(samples)])
                samples.append(detail)
            else:
                detail = self.generated(request, "extract")
                self.finish(detail)
        elif name == "la_consensus":
            items = consensus(self.row["samples"])
            self.row["revision_source"] = {
                "commit": SC_COMMIT,
                "function": "two_stage_majority_voting",
            }
            detail = {"raw": json.dumps({"items": items}), "items": items, "invalid": 0}
            self.finish(detail)
        elif name == "la_verify_candidate":
            index = arguments["index"]
            candidate = self.row["initial"][index]
            request = question(self.task, self.view, candidate, self.plan["verifier"])
            raw = self.invoke(request, "verify")
            keep = decision(raw)
            detail = {"candidate": candidate, "answer": raw, "keep": keep}
            self.row["checks"].append(detail)
            if keep:
                self.row["output"].append(candidate)
        else:
            groups, meta = klan_batch(self.klan_cli, [self.view])
            detail = {
                "spans": {
                    key: [list(span) for span in sorted(spans)]
                    for key, spans in groups[self.view["id"]].items()
                },
                "source": meta,
            }
            self.diagnostic_done = True
        self.row["operations"].append(
            {"tool": name, "arguments": arguments, "result": detail}
        )
        self.pending = None
        # The local loop needs only a receipt. The full result stays in the run record.
        return '{"ok":true}'


class _Scheduler:
    """Ouroboros chat adapter whose responses are local tool calls, not model output."""

    def __init__(self, state):
        self.state = state

    def default_model(self):
        return "languageagent-fixed-workflow"

    def chat(self, **kwargs):
        state = self.state
        if state.pending is not None and state.failure is None:
            state.failure = RuntimeError(
                "Native tool dispatch did not complete the scheduled operation"
            )
        call = state.next_call() if state.failure is None else None
        if call is not None:
            offered = {
                entry["function"]["name"]
                for entry in kwargs.get("tools") or []
                if entry.get("type") == "function"
            }
            if call[0] not in offered:
                state.failure = RuntimeError(
                    f"Native tool schema unavailable: {call[0]}"
                )
                call = None
        if call is None:
            state.terminal_sent = True
            text = "Workflow failed." if state.failure else "Workflow completed."
            return {"role": "assistant", "content": text}, {}
        name, arguments = call
        state.pending = call
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"la_{len(state.row['operations']) + 1}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        }, {}


def _definition(name):
    indexed = name == "la_verify_candidate"
    return {
        "name": name,
        "description": {
            "la_draft": "Extract a first response without observations.",
            "la_sample": "Draw one independent extraction sample.",
            "la_consensus": "Vote over exact untyped spans.",
            "la_critique": "Check a draft against the public evidence.",
            "la_correct": "Generate a full corrected response.",
            "la_route": "Choose one registered source or direct extraction.",
            **{"la_" + k: v for k, v in SOURCES.items()},
            "la_extract": "Generate candidates for the public document.",
            "la_verify_candidate": "Verify one extracted occurrence.",
            "la_inspect_klan": "Read the local KLAN diagnostic for the public document.",
        }[name],
        "parameters": {
            "type": "object",
            "properties": {"index": {"type": "integer", "minimum": 0}}
            if indexed
            else {},
            "required": ["index"] if indexed else [],
            "additionalProperties": False,
        },
    }


class WorkflowRuntime:
    def __init__(self, run_loop, registry, entry, close_stores):
        self._run_loop, self._registry, self._entry = run_loop, registry, entry
        self._close_stores = close_stores

    def predict(self, graph, task, plan, view, send, klan_cli=None, *, observe=None):
        if not isinstance(graph, WorkflowGraph):
            raise TypeError("Expected WorkflowGraph")
        if graph.method == "consensus":
            if task != "ner" or plan["format"] != "span":
                raise ValueError("Consensus requires untyped span NER")
            require_sc_source()
        if graph.inspect_klan != (klan_cli is not None):
            raise ValueError(
                "The KLAN diagnostic requires an explicit executable and graph node"
            )
        if bool(graph.sources) != callable(observe):
            raise ValueError("Observation nodes require an explicit local toolbox")
        state = _State(
            graph,
            task,
            _plan(graph, task, plan),
            _view(task, view),
            send,
            klan_cli,
            observe,
        )

        def handler(name):
            def execute(ctx, **arguments):
                try:
                    return state.execute(name, arguments)
                except Exception as exc:  # noqa: BLE001 - propagate transport failure outside the native dispatcher
                    if state.failure is None:
                        state.failure = exc
                    return '{"ok":false}'

            return execute

        with tempfile.TemporaryDirectory(prefix="la-graph-") as folder:
            root = Path(folder)
            registry = self._registry(repo_dir=root, drive_root=root)
            registry._ctx.task_contract = {
                "allowed_resources": {"network": False, "web": False}
            }
            for node in state.row["workflow"]["nodes"]:
                name = node["tool"]
                registry.register(
                    self._entry(
                        name, _definition(name), handler(name), safety_policy="skip"
                    ),
                    origin=__name__,
                )
            messages = [
                {"role": "system", "content": "Execute the registered workflow tools."},
                {"role": "user", "content": "Run the fixed workflow."},
            ]
            try:
                _, _, trace = self._run_loop(
                    messages=messages,
                    tools=registry,
                    llm=_Scheduler(state),
                    drive_logs=root,
                    emit_progress=lambda *args, **kwargs: None,
                    incoming_messages=queue.Queue(),
                    task_id=root.name,
                    drive_root=root,
                )
            finally:
                self._close_stores(root)
        if state.failure is not None:
            raise state.failure
        if not state.terminal_sent or state.next_call() is not None:
            raise RuntimeError("Ouroboros ended without completing the workflow")
        native = [
            {
                "tool": row["tool"],
                "arguments": row["args"],
                "call_id": row["tool_call_id"],
                "is_error": row["is_error"],
            }
            for row in trace["tool_calls"]
        ]
        expected = [(row["tool"], row["arguments"]) for row in state.row["operations"]]
        observed = [(row["tool"], row["arguments"]) for row in native]
        if observed != expected or any(row["is_error"] for row in native):
            raise RuntimeError("Native dispatch evidence does not match the workflow")
        state.row["native_tool_calls"] = native
        return state.row


def load_workflow(repo):
    """Use the same immutable checkout as the baseline, with a fresh scoped registry."""
    root = Path(repo).resolve()
    git = ["git", "-C", str(root)]
    redirected = {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_NAMESPACE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    }
    env = {
        name: value
        for name, value in os.environ.items()
        if name.upper() not in redirected and not name.upper().startswith("GIT_CONFIG_")
    }
    env["GIT_OPTIONAL_LOCKS"] = "0"
    revision = subprocess.check_output(
        [*git, "rev-parse", "HEAD"], text=True, env=env
    ).strip()
    edits = subprocess.check_output(
        [*git, "status", "--porcelain", "--", "ouroboros"], env=env
    )
    if revision != UPSTREAM or edits:
        raise RuntimeError("Unexpected Ouroboros revision or local source changes")
    sys.path.insert(0, str(root))
    try:
        loop = importlib.import_module("ouroboros.loop")
        if Path(loop.__file__).resolve().parent.parent != root:
            raise RuntimeError("Wrong Ouroboros import")
        registry = importlib.import_module("ouroboros.tools.registry")
        catalog = importlib.import_module("ouroboros.tools.tool_catalog")
        store = importlib.import_module("ouroboros.store")
    finally:
        sys.path.remove(str(root))

    class ScopedRegistry(registry.ToolRegistry):
        def _load_modules(self):
            return catalog.ToolCatalog([])

    return WorkflowRuntime(
        loop.run_llm_loop,
        ScopedRegistry,
        catalog.ToolEntry,
        store.close_connections_under,
    )
