"""Per-event ledger. A lost delivery blocks replay until explicitly resolved."""

import json
import time

from languageagent import router
from languageagent.corpus import read, save
from languageagent.evidence import fingerprint
from languageagent.term_transport import local_wire

from .program import BASELINE, payload


def fixture(messages, kind):
    if kind == "reflect":
        return "'''" + BASELINE + "'''"
    if kind in ("ours", "fixed"):
        return json.dumps(
            {
                "shape": "specialists" if kind == "ours" else "mark",
                "pack": "domain" if kind == "ours" else "off",
                "instruction": BASELINE + " Проверка.",
                "modification": "fixture",
            }
        )
    if kind == "mark":
        return messages[1]["content"].splitlines()[0]
    return '{"ids":"[]"}' if kind == "select" else '{"items":"[]"}'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_response(item, mode):
    require(item["request_sha256"] == fingerprint(item["body"]), "Wrong request digest")
    result = item["response"]
    require(
        result.get("model") == item["body"]["model"]
        and result.get("finish_reason") == "stop",
        "Unfinished or rerouted response",
    )
    if mode == "paid":
        require(
            result.get("id") and str(result.get("provider")).lower() == "deepinfra",
            "No pinned provider receipt",
        )
    require(isinstance(result["raw"], str) and result["raw"].strip(), "Empty response")
    require(item["receipt"] == fingerprint(result), "Response changed")


class Ledger:
    def __init__(self, root, protocol, key, mode):
        self.folder = root / "events" / key
        self.folder.mkdir(parents=True, exist_ok=True)
        self.protocol = protocol
        self.key = key
        self.route = protocol["routes"][key]
        self.model = self.route["model"]
        self.mode = mode
        self.root = root
        self.used = set()

    def ask(self, messages, kind, phase, arm, uid, slot):
        blocked = self.folder / "pending"
        blocked.mkdir(exist_ok=True)
        if phase == "edit":
            require(
                uid == "edit" and kind in ("reflect", "fixed", "ours"), "Wrong proposal"
            )
            require(
                not (self.root / "application.started").exists()
                or (self.root / "frozen.json").exists(),
                "Invalid freeze",
            )
        else:
            section = {"graph_fit": "fit"}.get(phase, phase)
            require(
                uid in self.protocol["splits"][section]
                and kind in ("mark", "select", "index"),
                "Incorrect partition",
            )
            if phase == "application":
                require((self.root / "frozen.json").is_file(), "Missing freeze")
        event = {"phase": phase, "arm": arm, "uid": uid, "slot": slot, "kind": kind}
        key = fingerprint(event)
        path = self.folder / (key + ".json")
        require(key not in self.used, "Reused event without a program match")
        self.used.add(key)
        body = payload(self.route, messages, kind, self.protocol["settings"]["seed"])
        pending = blocked / (key + ".json")
        require(
            not pending.exists(), "Unconfirmed request. Review the provider history."
        )
        if path.exists():
            saved = read(path)
            require(
                saved["event"] == event and saved["body"] == body, "Recovery diverged"
            )
        else:
            if phase != "application" and (self.root / "frozen.json").exists():
                raise ValueError("Cannot extend search")
            with pending.open("x", encoding="utf8") as stream:
                json.dump({"event": event, "request_sha256": fingerprint(body)}, stream)
            started = time.perf_counter()
            if self.mode == "fixture":
                result = {
                    "raw": fixture(messages, kind),
                    "model": self.model,
                    "finish_reason": "stop",
                    "provider": "fixture",
                }
            else:
                data = (
                    local_wire("chat/completions", body)
                    if self.mode == "local"
                    else router.wire("chat/completions", body, service="routerai")
                )
                if "http_error" in data or "error" in data:
                    raise RuntimeError(
                        "Provider failed, no retry: "
                        + str(data.get("http_error", "server"))
                    )
                (choice,) = data["choices"]
                result = {
                    "raw": choice["message"]["content"],
                    "model": data.get("model"),
                    "provider": data.get("provider"),
                    "id": data.get("id"),
                    "finish_reason": choice.get("finish_reason"),
                    "tokens": {
                        k: v
                        for k, v in (data.get("usage") or {}).items()
                        if k in ("prompt_tokens", "completion_tokens")
                        and type(v) is int
                    },
                }
            result["elapsed"] = round(time.perf_counter() - started, 4)
            saved = {
                "event": event,
                "body": body,
                "request_sha256": fingerprint(body),
                "response": result,
                "receipt": fingerprint(result),
            }
            save(path, saved)
            check_response(saved, self.mode)
            pending.unlink()
        check_response(saved, self.mode)
        return saved["response"]["raw"], key
