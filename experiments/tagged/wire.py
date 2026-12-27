"""An immutable per-request receipt. Output violations block the whole measurement."""

import json
from copy import deepcopy
from time import perf_counter

from experiments.roles.actors import native_request
from experiments.roles.transport import check_response, require
from languageagent import router
from languageagent.corpus import read, save
from languageagent.evidence import fingerprint
from languageagent.term_transport import local_wire

from .codec import decode, encode, tag_body


def exchange(mode, body, fake):
    if mode == "fixture":
        return {
            "raw": fake,
            "model": body["model"],
            "provider": "fixture",
            "finish_reason": "stop",
        }
    if mode == "paid":
        data = router.wire("chat/completions", body, service="routerai")
    elif mode == "local":
        data = local_wire("chat/completions", body)
    else:
        raise ValueError("Unknown execution mode")
    if "http_error" in data or "error" in data:
        raise RuntimeError(
            f"Unconfirmed provider request {data.get('http_error', 'server')}"
        )
    (choice,) = data["choices"]
    return {
        "raw": choice["message"]["content"],
        "id": data.get("id"),
        "model": data.get("model"),
        "provider": data.get("provider"),
        "finish_reason": choice.get("finish_reason"),
        "tokens": {
            k: (data.get("usage") or {}).get(k)
            for k in ("prompt_tokens", "completion_tokens")
        },
    }


def checked(item, mode, event, body):
    require(item["event"] == event and item["body"] == body, "Payload mismatch")
    check_response(item, mode)
    if mode != "fixture":
        require(
            all(
                type(item["response"]["tokens"].get(k)) is int
                and item["response"]["tokens"][k] > 0
                for k in ("prompt_tokens", "completion_tokens")
            ),
            "Missing token counts",
        )
    return item["response"]["raw"]


class Journal:
    def __init__(self, root, protocol, key, loop, *, readonly=False):
        self.root = root
        self.mode = protocol["mode"]
        self.key = key
        self.route = protocol["routes"][key]
        self.seed = protocol["settings"]["seed"]
        self.loop = loop
        self.readonly = readonly
        self.used = set()

    def request(self, event, body, fake):
        key = fingerprint(event)
        require(key not in self.used, "Event repeated")
        self.used.add(key)
        folder = self.root / "events" / self.key
        path = folder / (key + ".json")
        pending = folder / "pending" / path.name
        require(not pending.exists(), "Check previous delivery before resuming")
        if path.exists():
            item = read(path)
        else:
            require(not self.readonly, "Missing recorded event")
            pending.parent.mkdir(parents=True, exist_ok=True)
            req = {"event": event, "request_sha256": fingerprint(body)}
            with pending.open("x", encoding="utf8") as handle:
                json.dump(req, handle)
            start = perf_counter()
            result = exchange(self.mode, body, fake)
            result["elapsed"] = round(perf_counter() - start, 4)
            item = {
                **req,
                "body": body,
                "response": result,
                "receipt": fingerprint(result),
            }
            save(path, item)
            pending.unlink()
        return checked(item, self.mode, event, body), key

    def tag(self, event, messages, n, *, raw=False, task_id=None):
        box = {}

        def send(actual):
            clean = actual if raw else native_request(messages, actual)
            body = tag_body(self.route, clean, n, self.seed)
            fake = json.dumps({"tags": encode(n, [])})
            text, key = self.request(event, body, fake)
            box.update(event=key, output=decode(text, n))
            return text, {}

        if raw:
            send(messages)
        else:
            self.loop(
                deepcopy(messages),
                send,
                self.route["model"],
                task_id=task_id or fingerprint(event)[:24],
            )
        return box
