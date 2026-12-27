"""Paired extraction and one round of CRITIC on a shared, immutable prediction."""

import re
from collections import Counter
from copy import deepcopy
from functools import partial

from .engine import Engine, log
from .evidence import fingerprint
from .optimize import base
from .task import gold, parse, prompt, public, score
from .tool_study import (
    DIRECT,
    HIDDEN,
    ROUTED,
    TARGETS,
    VISIBLE,
    configurations,
    output,
    portfolio,
    receipts,
)
from .workflow import WorkflowGraph

SOURCE = "klan_phrases"
RAW, DRAFT = "llm", "gepa"
POLICIES = (DIRECT, VISIBLE, ROUTED)
NATIVE, FIXED, OURS = "ouroboros", "aflow_fixed", "ours"
ARMS = (RAW, NATIVE, DRAFT, *POLICIES, FIXED, OURS)
LAB_ARMS = (DRAFT, *POLICIES)


def graphs(hidden=False):
    variants = configurations(base("ner"), SOURCE, (SOURCE,), "critic")
    return {
        RAW: WorkflowGraph(),
        DRAFT: WorkflowGraph(),
        **{k: v for k, v in variants.items() if hidden or k != HIDDEN},
    }


class SearchEngine(Engine):
    """Use the same Ouroboros extraction operation while GEPA evaluates instructions."""

    def predict(self, arm, phase, plan, view):
        row = self.loop.predict(
            WorkflowGraph(),
            self.task,
            plan,
            view,
            lambda messages, kind: self.api.call(
                messages, arm, phase, view["id"], kind
            ),
        )
        for name in ("output", "initial"):
            row[name] = list(map(tuple, row[name]))
        return row


def selection(records):
    return portfolio({k: records[k] for k in POLICIES})


def shared_send(send, draft, messages, kind):
    if kind != "extract":
        return send(messages, kind)
    if fingerprint(messages) != draft["request_sha256"]:
        raise ValueError("Draft request changed")
    (usage,) = draft["usage"]
    return draft["raw"], {**usage, "shared_from": DRAFT}


def annotate(doc, row):
    row["reference"] = gold(doc, "ner")
    row["score"] = score(row["reference"], list(output(row).elements()), row["invalid"])
    return row


def baseline(view, send, loop, model):
    """Keep the stock one-turn context, normalizing only its volatile timestamp."""
    request = prompt(view, "ner", base("ner"))
    sent = []

    def capture(messages):
        if messages[:2] != request or len(messages) != 4:
            raise ValueError("Unexpected Ouroboros input")
        roster, facts = messages[2:]
        if not (
            roster["content"].startswith("[System task message]\n[INDEPENDENT_ROOTS]")
            and "\n- (none)\n" in roster["content"]
            and facts["content"].startswith("[CONTEXT_FACTS] round 1")
        ):
            raise ValueError("Unknown native context")
        clean = deepcopy(messages)
        fixed, count = re.subn(
            r"time sampled \d{4}-\d\d-\d\dT[\d:.]+Z;",
            "time sampled [UTC];",
            facts["content"],
        )
        if count != 1:
            raise ValueError("Unrecognized native clock")
        clean[-1]["content"] = fixed
        sent.append(fingerprint(clean))
        return send(clean, "extract")

    if loop is None:
        sent.append(fingerprint(request))
        raw = send(request, "extract")[0]
    else:
        raw = loop(deepcopy(request), capture, model)
    if len(sent) != 1:
        raise ValueError("Baseline must execute exactly one turn")
    items, invalid = parse(raw, view, "ner", "span")
    values = [list(i) for i in items]
    return {
        "id": view["id"],
        "raw": raw,
        "output": values,
        "initial": values,
        "request_sha256": sent[0],
        "invalid": invalid,
        "operations": [],
        "native_tool_calls": [],
        "usage": [{"kind": "extract"}],
        "executor": NATIVE if loop else RAW,
    }


def predict_graph(runtime, plan, policy, view, send, box, draft=None):
    graph = graphs()[policy]
    row = runtime.predict(
        graph,
        "ner",
        plan,
        view,
        partial(shared_send, send, draft) if draft is not None else send,
        observe=box if graph.sources else None,
    )
    row["receipts"] = receipts(row)
    if draft is not None and (
        row["draft"]["raw"] != draft["raw"]
        or row["draft"]["items"] != draft["output"]
        or row["draft"]["invalid"] != draft["invalid"]
        or row["request_sha256"] != draft["request_sha256"]
    ):
        raise ValueError("Unpaired draft")
    return row


def evaluate(
    api,
    runtime,
    docs,
    plan,
    box,
    phase,
    folder,
    *,
    hidden=False,
    lab=False,
    programs=None,
    native=None,
    shared=None,
):
    """Inference is label blind. Reuse an identical graph within the same test cell."""
    specs = graphs(hidden)
    if lab:
        specs.pop(RAW)
        plan = dict(base("ner"), instruction=TARGETS["inscriptor"])
    full = not lab and phase == "test"
    if shared is not None and not full:
        raise ValueError("Only frozen RuSERRC applications can share predictions")
    if full and (not native or not programs or set(programs) != {FIXED, OURS}):
        raise ValueError("Missing frozen graph pair or native control")
    arms = ARMS if full else tuple(specs)
    records = {k: [] for k in arms}
    policies = [k for k in specs if k not in (RAW, DRAFT)]
    for i, doc in enumerate(docs):
        view = public(doc, "ner")
        offset = i % len(policies)
        controls = (
            ([RAW, NATIVE] if i % 2 == 0 else [NATIVE, RAW])
            if full
            else ([] if lab else [RAW])
        )
        applications = ([FIXED, OURS] if i % 2 == 0 else [OURS, FIXED]) if full else []
        order = (
            controls + [DRAFT] + policies[offset:] + policies[:offset] + applications
        )
        # Share only unannotated outputs within the current target, seed and document.
        # The self and teacher searches never have access to this cache.
        cached = (
            {}
            if shared is None
            else shared.setdefault(fingerprint([api.model, api.seed, view]), {})
        )
        previous_keys = set(cached)
        for arm in order:

            def send(messages, kind, arm=arm, uid=doc["id"]):
                return api.call(messages, arm, phase, uid, kind)

            if arm in (RAW, NATIVE):
                if arm in cached:
                    row = deepcopy(cached[arm])
                    row["reused_from"] = "self." + arm
                else:
                    row = baseline(
                        view, send, native if arm == NATIVE else None, api.model
                    )
                    cached[arm] = deepcopy(row)
            elif arm == HIDDEN:
                row = runtime.predict(
                    specs[arm],
                    "ner",
                    plan,
                    view,
                    partial(shared_send, send, records[DRAFT][-1]),
                    observe=box,
                )
            else:
                if arm in (FIXED, OURS):
                    config = programs[arm]
                    instruction, policy = config["instruction"], config["policy"]
                else:
                    instruction, policy = plan["instruction"], arm
                if policy not in LAB_ARMS or (arm == FIXED and policy != DRAFT):
                    raise ValueError("Invalid frozen topology")
                # An AFlow graph can generate its own draft. Never substitute
                # that correction for a check of a different, shared draft.
                previous_draft = (
                    cached.get((instruction, DRAFT)) if policy != DRAFT else None
                )
                key = (instruction, policy)
                if previous_draft:
                    key += (fingerprint(previous_draft[1]["raw"]),)
                if key in cached:
                    source, row = cached[key]
                    row = deepcopy(row)
                    row["reused_from"] = (
                        "self." if key in previous_keys else ""
                    ) + source
                else:
                    row = predict_graph(
                        runtime,
                        dict(plan, instruction=instruction),
                        policy,
                        view,
                        send,
                        box,
                        previous_draft[1] if previous_draft else None,
                    )
                    cached[key] = (arm, deepcopy(row))
                row["policy"] = policy
            row["receipts"] = receipts(row)
            row["usage"] = [
                {k: u[k] for k in ("kind", "shared_from") if k in u}
                for u in row["usage"]
            ]
            records[arm].append(row)
        reference = records[VISIBLE][-1]["receipts"]
        for arm in order:
            row = records[arm][-1]
            selected = row.get("routing", {}).get("selected")
            should_call = (
                arm == HIDDEN or row.get("policy") == VISIBLE or selected == SOURCE
            )
            if set(reference) != {SOURCE} or row["receipts"] != (
                reference if should_call else {}
            ):
                raise ValueError("Missing or inconsistent KLAN receipt")
            if (
                hidden
                and arm == HIDDEN
                and row["critique_sha256"] != records[DIRECT][-1]["critique_sha256"]
            ):
                raise ValueError("Hidden KLAN observation affected the critique prompt")
            if not api.fixture:
                annotate(doc, row)
            log(folder / "predictions.jsonl", {"arm": arm, **row})
    return records


def diagnostics(rows):
    return {
        "documents": len(rows),
        "policies": dict(
            Counter(r.get("policy", r.get("executor", "other")) for r in rows)
        ),
        "reused": sum("reused_from" in r for r in rows),
        "invoked": sum(SOURCE in r["receipts"] for r in rows),
        "delivered": sum(SOURCE in r.get("delivered", {}) for r in rows),
        "nonempty": sum(
            bool(op["result"]["observation"]["phrases"])
            for r in rows
            for op in r["operations"]
            if op["tool"] == "la_" + SOURCE
        ),
        "routes": dict(
            Counter(
                r["routing"]["selected"] if r["routing"]["valid"] else "invalid"
                for r in rows
                if "routing" in r
            )
        ),
        "revisions": sum(any(u["kind"] == "correct" for u in r["usage"]) for r in rows),
        "invalid": sum(r["invalid"] for r in rows),
    }
