"""An explicit, fixed OpenRouter route. No key storage or implicit fallback."""

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from .corpus import digest

MODEL = "qwen/qwen3.5-9b"
TAG = "deepinfra/bf16"
RATES = (0.10, 0.15)  # maximum USD per million tokens


def wire(path, payload=None):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        raise RuntimeError("Install PowerShell 7 for the OpenRouter transport")
    req = {"path": path, "payload": json.dumps(payload, ensure_ascii=False)}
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
        timeout=120,
    )
    if proc.returncode:
        raise RuntimeError("OpenRouter transport failed, check PowerShell availability")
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
        "usd_per_million": price,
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

    def __init__(self, route, folder, seed, max_calls, usd, rates=RATES):
        require_key()
        self.route, self.folder, self.seed = route, folder, seed
        self.model = route["model"]
        self.max_calls, self.usd, self.rates = max_calls, usd, rates
        self.cost = self.calls = 0
        self.tokens = 0
        self.last_start = 0
        self.failure = None

    def call(self, messages, arm, phase, uid, kind="extract"):
        if self.failure:
            raise RuntimeError(self.failure)
        try:
            return self._call(messages, arm, phase, uid, kind)
        except Exception as exc:
            # Do not let an upstream runtime turn a transport error into a prediction.
            self.failure = str(exc)
            raise

    def _call(self, messages, arm, phase, uid, kind):
        cap = 512 if kind == "reflect" else 768
        route = self.route
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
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
            body["seed"] = self.seed
        if "reasoning" in params:
            body["reasoning"] = {"enabled": False}
        if kind != "reflect" and "response_format" in params:
            body["response_format"] = {"type": "json_object"}
        raw = json.dumps(body, ensure_ascii=False).encode()
        # Conservative estimate. A provider-side key cap is the authoritative stop.
        reserve = ((len(raw) + 512) * self.rates[0] + cap * self.rates[1]) / 1e6
        for attempt in range(3):
            if self.calls >= self.max_calls or self.cost + reserve > self.usd:
                raise RuntimeError("Search or evaluation budget exhausted")
            if self.model.endswith(":free"):
                time.sleep(max(0, 3.2 - (time.monotonic() - self.last_start)))
            self.calls += 1
            self.last_start = time.monotonic()
            result = wire("chat/completions", body)
            if result.get("http_error") != 429 or attempt == 2:
                break
            time.sleep(max(result.get("retry", 0), 2 ** (attempt + 1)))
        if "http_error" in result or "error" in result:
            raise RuntimeError(
                f"OpenRouter request failed: {result.get('http_error', 'provider error')}"
            )
        usage = result["usage"]
        self.tokens += usage["prompt_tokens"] + usage["completion_tokens"]
        cost = float(usage["cost"])
        self.cost += cost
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
        with (self.folder / "usage.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(event) + "\n")
        if event["model"] != self.model or event["provider"] != route["provider"]:
            raise RuntimeError("Route changed, do not pool this run")
        if self.cost > self.usd or cost < 0:
            raise RuntimeError("Provider reported cost outside budget")
        return result["choices"][0]["message"].get("content") or "", usage
