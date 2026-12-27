"""Isolated PowerShell gateway for OpenRouter and RouterAI. No key storage or implicit fallback."""

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from threading import Lock

from .budget import DEFAULT_RATES, BudgetTracker, Limits, money
from .corpus import digest
from .revision import SAMPLE_KINDS, TEMPERATURE

MODEL = "qwen/qwen3.5-9b"
TAG = "deepinfra/bf16"
RATES = DEFAULT_RATES  # maximum USD per million tokens


def wire(path, payload=None, *, service="openrouter"):
    if service not in ("openrouter", "routerai"):
        raise ValueError("Unknown gateway")
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        raise RuntimeError("Install PowerShell to use the external model service")
    req = {
        "service": service,
        "path": path,
        "payload": json.dumps(payload, ensure_ascii=False),
    }
    proc = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(Path(__file__).with_suffix(".ps1")),
        ],
        input=json.dumps(req).encode(),
        capture_output=True,
        check=False,
        timeout=510 if service == "routerai" and payload is not None else 120,
    )
    if proc.returncode:
        raise RuntimeError("API transport failed, check PowerShell availability")
    try:
        resp = json.loads(proc.stdout)
    except ValueError:
        raise RuntimeError("Invalid API response, request not retried") from None
    if not isinstance(resp, dict):
        raise TypeError("Unexpected API response")
    return resp


def get(path):
    res = wire(path)
    if "data" not in res:
        raise RuntimeError(
            f"OpenRouter GET {path} failed, HTTP {res.get('http_error')}"
        )
    return res["data"]


def check(model=MODEL, tag=TAG, rates=RATES):
    if not re.fullmatch(r"[\w.-]+/[\w.:-]+", model):
        raise ValueError("Use an explicit model ID")
    providers = get(f"models/{model}/endpoints")["endpoints"]
    item = next((x for x in providers if x["tag"] == tag), None)
    if not item:
        raise ValueError(
            f"Route unavailable, available tags: {[p['tag'] for p in providers]}"
        )
    pricing = item["pricing"]
    price = [round(float(pricing[k]) * 1e6, 10) for k in ("prompt", "completion")]
    if any(v > b + 1e-9 for v, b in zip(price, rates)) or float(
        pricing.get("request") or 0
    ):
        raise ValueError(f"Price changed, please review: {price}")
    return {
        "model": model,
        "provider": item["provider_name"],
        "tag": tag,
        "quantization": item.get("quantization"),
        "params": item["supported_parameters"],
    }


def require_key():
    if not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "OPENROUTER_API_KEY missing. Use the interactive launch script."
        )


class Router:
    fixture = False

    def __init__(
        self, route, folder, seed, max_calls, usd, rates=RATES, *, budget=None
    ):
        require_key()
        self.route, self.folder, self.seed = route, folder, seed
        self.model = route["model"]
        self.max_calls, self.usd, self.rates = max_calls, usd, rates
        self.cost = self.calls = self.tokens = 0
        self.last_start = 0
        self.failure = None
        self._error = None
        self._lock = Lock()
        self._application_open = False
        if budget is not None and (
            budget.total.calls > max_calls or budget.total.usd > money(usd)
        ):
            raise ValueError("The budget plan cannot raise the existing run limits")
        self.budget = BudgetTracker(budget, rates) if budget is not None else None

    def budget_snapshot(self):
        if self.budget is None:
            return None
        with self._lock:
            return self.budget.snapshot()

    def freeze_search(self):
        """Call after saving all eligible plans and before loading test data."""
        with self._lock:
            if self._error is not None:
                raise self._error
            self._application_open = True

    def call(self, messages, arm, phase, uid, kind="extract"):
        with self._lock:
            if self._error is not None:
                raise self._error
            try:
                if (
                    self.budget is not None
                    and (phase == "test") != self._application_open
                ):
                    raise RuntimeError(
                        "Search and application are separated by freeze_search()"
                    )
                return self._call(messages, arm, phase, uid, kind)
            except Exception as exc:
                # Do not let an upstream runtime turn a transport or budget error into a prediction.
                self.failure = str(exc)
                self._error = exc
                raise

    def response_format(self, kind):
        if kind != "reflect" and "response_format" in self.route["params"]:
            return {"type": "json_object"}

    def completion_cap(self, kind):
        return 512 if kind == "reflect" else 768

    def _call(self, messages, arm, phase, uid, kind):
        cap = self.completion_cap(kind)
        route = self.route
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": TEMPERATURE if kind in SAMPLE_KINDS else 0,
            "max_tokens": cap,
            "provider": {
                "order": [route["tag"]],
                "only": [route["tag"]],
                "allow_fallbacks": False,
                "max_price": {"prompt": self.rates[0], "completion": self.rates[1]},
            },
        }
        params = route["params"]
        if "seed" in params:
            body["seed"] = (
                self.seed + SAMPLE_KINDS.index(kind)
                if kind in SAMPLE_KINDS
                else self.seed
            )
        if "reasoning" in params:
            body["reasoning"] = {"enabled": False}
        response_format = self.response_format(kind)
        if response_format:
            body["response_format"] = response_format
        raw = json.dumps(body, ensure_ascii=False).encode()
        prompt_reserve = len(raw) + 512
        reserve = (prompt_reserve * self.rates[0] + cap * self.rates[1]) / 1e6
        for attempt in range(3):
            if self.budget is None and (
                self.calls >= self.max_calls or self.cost + reserve > self.usd
            ):
                raise RuntimeError("Search or evaluation budget exhausted")
            if self.model.endswith(":free"):
                time.sleep(max(0, 3.2 - (time.monotonic() - self.last_start)))
            context = arm, phase, uid, kind
            result = self._attempt(body, context, prompt_reserve, cap)
            if result.get("http_error") != 429 or attempt == 2:
                break
            time.sleep(max(result.get("retry", 0), 2 ** (attempt + 1)))
        if "http_error" in result or "error" in result:
            raise RuntimeError(
                f"OpenRouter request failed: {result.get('http_error', 'provider error')}"
            )
        usage = result["usage"]
        if self.budget is None:
            self._record_usage(usage)
        cost = float(usage["cost"])
        event = {
            "arm": arm,
            "phase": phase,
            "uid": uid,
            "kind": kind,
            "number": self.calls,
            "model": result.get("model"),
            "provider": result.get("provider"),
            "prompt": usage["prompt_tokens"],
            "completion": usage["completion_tokens"],
            "cost": cost,
            "elapsed": round(time.monotonic() - self.last_start, 3),
            "finish": result["choices"][0]["finish_reason"],
            "sha256": digest(raw),
        }
        self._log("usage.jsonl", event)
        if event["model"] != self.model or event["provider"] != route["provider"]:
            raise RuntimeError("Route changed, do not pool this run")
        if self.budget is None and (self.cost > self.usd or cost < 0):
            raise RuntimeError("Provider reported cost outside budget")
        if self.budget is not None and event["finish"] == "length":
            raise RuntimeError(
                f"Truncated {kind} response in {arm}/{phase}; experiment incomplete"
            )
        return result["choices"][0]["message"].get("content") or "", usage

    def _attempt(self, body, context, prompt_reserve, completion_reserve):
        arm, phase, uid, kind = context
        ticket = (
            self.budget.begin(arm, phase, prompt_reserve, completion_reserve)
            if self.budget is not None
            else None
        )
        self.calls += 1
        self.last_start = time.monotonic()
        if ticket is None:
            return wire("chat/completions", body)
        result = None
        error = None
        try:
            result = wire("chat/completions", body)
            usage = result.get("usage")
            if usage is not None:
                try:
                    self.budget.settle(ticket, usage)
                finally:
                    # A valid provider charge is reported even if it exceeded a ceiling.
                    if ticket.settled:
                        self._record_usage(usage)
            elif "http_error" not in result and "error" not in result:
                raise RuntimeError("Provider response omitted usage")
            return result
        except Exception as exc:
            error = type(exc).__name__
            raise
        finally:
            self._log(
                "budget_attempts.jsonl",
                {
                    "arm": arm,
                    "phase": phase,
                    "uid": uid,
                    "kind": kind,
                    "number": self.calls,
                    "http_error": result.get("http_error")
                    if result is not None
                    else None,
                    "usage_reported": ticket.settled,
                    "reported": result["usage"] if ticket.settled else None,
                    "reservation": Limits(
                        1, ticket.held_tokens, ticket.held_usd
                    ).as_dict(),
                    "error": error,
                },
            )

    def _record_usage(self, usage):
        self.tokens += usage["prompt_tokens"] + usage["completion_tokens"]
        self.cost += float(usage["cost"])

    def _log(self, filename, event):
        with (self.folder / filename).open("a", encoding="utf8") as file:
            file.write(json.dumps(event) + "\n")
