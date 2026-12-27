"""OpenAI-compatible inference for a fixed protocol, with exact prefix replay."""

import json
import os
import re
from http.client import HTTPConnection
from time import perf_counter

from . import router
from .corpus import read, save
from .engine import log
from .evidence import fingerprint
from .term_audit import validate_events
from .term_format import SPAN_OPS, SPAN_PATTERN, decode_spans, wire_messages
from .term_mutators import EDITS, endpoints
from .terms import ARMS, DRAFT, FIXED, HIDDEN, LAB_ARMS, OURS, SOURCE
from .tool_study import Scripted

# Ginart et al., TMLR, Appendix A.2. Shared generation parameter in every arm.
FREQUENCY_PENALTY = 0.1


def local_wire(path, payload=None):
    # Loopback only. Never follow redirects, forward credentials or use HTTP proxies.
    port = int(os.getenv("LANGUAGEAGENT_LOCAL_PORT", "8000"))
    if not 1 <= port <= 65535:
        raise ValueError("Invalid local port")
    connection = HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        body = (
            None
            if payload is None
            else json.dumps(payload, ensure_ascii=False).encode()
        )
        connection.request(
            "GET" if body is None else "POST",
            "/v1/" + path,
            body,
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local server returned HTTP {response.status}")
        return json.loads(response.read())
    finally:
        connection.close()


def local_routes(config):
    ids = {model["id"] for model in local_wire("models")["data"]}
    if not set(endpoints(config).values()) <= ids:
        raise ValueError(
            "Local server must expose the five targets and the exact teacher ID"
        )
    return {
        key: {
            "model": model,
            "tag": "local",
            "port": int(os.getenv("LANGUAGEAGENT_LOCAL_PORT", "8000")),
        }
        for key, model in endpoints(config).items()
    }


def check_routes(config):
    routes = {}
    for role, model in endpoints(config).items():
        if not re.fullmatch(r"[\w.-]+/[\w.:-]+", model):
            raise ValueError("Use an explicit model ID")
        data = router.wire(f"models/{model}/endpoints", service="routerai")["data"]
        if data["id"] != model:
            raise ValueError(f"Unexpected catalog ID for {role}")
        item = next((p for p in data["endpoints"] if p["tag"] == "deepinfra"), None)
        needed = {
            "seed",
            "response_format",
            "structured_outputs",
            "temperature",
            "frequency_penalty",
        }
        if (
            not item
            or item["status"] != 0
            or not needed.issubset(item["supported_parameters"])
        ):
            raise ValueError(
                f"Missing pinned endpoint or generation parameters for {role}"
            )
        routes[role] = {
            "model": model,
            "provider": item["provider_name"],
            "tag": item["tag"],
            "quantization": item["quantization"],
            "reasoning": "reasoning" in item["supported_parameters"],
        }
    return routes


def request_body(route, messages, kind, seed):
    body = {
        "model": route["model"],
        "messages": wire_messages(messages, kind),
        "temperature": 0,
        "frequency_penalty": FREQUENCY_PENALTY,
        "seed": seed,
    }
    if route["tag"] != "local":
        body["provider"] = {
            "order": [route["tag"]],
            "only": [route["tag"]],
            "allow_fallbacks": False,
        }
        if route.get("reasoning"):
            body["reasoning"] = {"enabled": False}
    if kind in ("graph_fixed", "graph_structural"):
        policies = [DRAFT] if kind == "graph_fixed" else list(LAB_ARMS)
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "workflow_edit",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "instruction": {"type": "string"},
                        "policy": {"type": "string", "enum": policies},
                        "modification": {"type": "string"},
                    },
                    "required": ["instruction", "policy", "modification"],
                    "additionalProperties": False,
                },
            },
        }
    elif kind == "critique":
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "critique",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "correct": {"type": "boolean"},
                        "feedback": {"type": "string"},
                    },
                    "required": ["correct", "feedback"],
                    "additionalProperties": False,
                },
            },
        }
    elif kind in ("extract", "correct", "route"):
        # Uniform syntax only. The scorer still checks bounds and multiplicity.
        routing = kind == "route"
        field = "route" if routing else "items"
        value = (
            {"type": "string", "enum": ["none", SOURCE]}
            if routing
            else {"type": "string", "pattern": SPAN_PATTERN}
        )
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "source_choice" if routing else "term_spans",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {field: value},
                    "required": [field],
                    "additionalProperties": False,
                },
            },
        }
    elif kind != "reflect":
        raise ValueError("Unknown operation")
    return body


def infer(route, messages, kind, seed):
    body = request_body(route, messages, kind, seed)
    started = perf_counter()
    if route["tag"] == "local":
        result = local_wire("chat/completions", body)
    else:
        result = router.wire("chat/completions", body, service="routerai")
    elapsed = perf_counter() - started
    if "http_error" in result or "error" in result:
        raise RuntimeError(
            f"Inference failed: {result.get('http_error', 'server error')}"
        )
    if result.get("model") != route["model"]:
        raise RuntimeError("Unexpected model identity")
    if route["tag"] != "local" and result.get("provider") not in (
        route["provider"],
        route["tag"],
        None,
    ):
        raise RuntimeError("Provider changed")
    (choice,) = result["choices"]
    if choice.get("finish_reason") != "stop":
        raise RuntimeError("Incomplete generation")
    raw = choice["message"]["content"]
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Empty generation")
    evidence = {
        "model": result["model"],
        "provider": result.get("provider"),
        "id": result.get("id"),
        "finish_reason": choice["finish_reason"],
        "elapsed_s": round(elapsed, 4),
        "tokens": {
            name: value
            for name, value in (result.get("usage") or {}).items()
            if name in ("prompt_tokens", "completion_tokens") and type(value) is int
        },
        "payload_sha256": fingerprint(body),
    }
    if kind in SPAN_OPS:
        evidence["wire_content"] = raw
        raw = decode_spans(raw)
    return raw, evidence


class Transport:
    """Replay only matching, complete inputs. A pending request blocks further calls."""

    def __init__(
        self,
        folder,
        route,
        seed,
        stage,
        *,
        pilot=False,
        protocol=None,
        extra=(),
        proposer=None,
    ):
        self.protocol, self.extra = protocol, extra
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.fixture = route is None
        self.route, self.seed = route, seed
        if proposer is not None and (self.fixture or stage not in ("fit", "aflow")):
            raise ValueError("External proposer outside search")
        self.proposer = route if proposer is None else proposer
        self.model = route["model"] if route else "offline/fixture"
        self.arms = {
            "aflow": (FIXED, OURS),
            "fit": (DRAFT,),
            "validate": (*ARMS, HIDDEN) if pilot else ARMS,
            "apply": ARMS,
        }[stage]
        self.application = stage == "apply"
        self.stage = stage
        self.pending = folder / "pending.json"
        self.done = folder / "completed.json"
        self.path = folder / "messages.jsonl"
        self.position = 0
        if self.pending.exists():
            raise RuntimeError(f"Unresolved provider request, check {self.pending}")
        if self.fixture:
            self.client = Scripted()
            self.client.task, self.client.source = "ner", SOURCE
        self.history = []
        if self.path.exists():
            with self.path.open(encoding="utf8") as f:
                self.history = [json.loads(line) for line in f]
        if self.done.exists() and read(self.done)["journal"] != fingerprint(
            self.history
        ):
            raise ValueError("Changed completed request history")

    def call(self, messages, arm, phase, uid, kind="extract"):
        if self.pending.exists():
            raise RuntimeError(f"Unresolved provider request, check {self.pending}")
        if (
            phase not in ("train", "val", "test")
            or (phase == "test") != self.application
            or (self.stage == "validate" and phase != "val")
            or (kind in EDITS and (phase != "train" or self.stage != EDITS[kind]))
            or arm not in self.arms
        ):
            raise ValueError("Request outside the active stage")
        route = self.proposer if kind in EDITS else self.route
        request = {
            "messages": messages,
            "arm": arm,
            "phase": phase,
            "uid": uid,
            "kind": kind,
        }
        if self.protocol is not None:
            validate_events(
                self.protocol, self.stage, [request], self.extra, before_send=True
            )
        if self.position < len(self.history):
            item = self.history[self.position]
            if not self.fixture and item["response"]["payload_sha256"] != fingerprint(
                request_body(route, messages, kind, self.seed)
            ):
                raise ValueError("Recovery payload diverged from the recorded request")
            if any(item[k] != v for k, v in request.items()):
                raise ValueError("Recovery request diverged from the recorded sequence")
        else:
            if self.done.exists():
                raise ValueError("Cannot extend a completed stage")
            if self.fixture:
                if kind in ("graph_fixed", "graph_structural"):
                    raw = json.dumps(
                        {
                            "instruction": "Offline fixture",
                            "policy": DRAFT if arm == FIXED else "tool_routed",
                            "modification": f"fixture-{self.position}",
                        }
                    )
                else:
                    raw, _ = self.client.call(messages, arm, phase, uid, kind)
            else:
                save(
                    self.pending,
                    {"position": self.position, "request": fingerprint(request)},
                )
                raw, evidence = infer(route, messages, kind, self.seed)
            item = {**request, "raw": raw}
            if not self.fixture:
                item["response"] = evidence
            log(self.path, item)
            self.history.append(item)
            if not self.fixture:
                self.pending.unlink()
        self.position += 1
        return item["raw"], {}

    def finish(self):
        if self.position != len(self.history):
            raise ValueError("Unused responses in recovery")
        # All frozen programs may coincide, so a paired application can be all reuses.
        if not self.history:
            self.path.touch(exist_ok=True)
        result = {"journal": fingerprint(self.history), "responses": self.position}
        if self.done.exists() and read(self.done) != result:
            raise ValueError("Completed ledger changed")
        save(self.done, result)
        return result
