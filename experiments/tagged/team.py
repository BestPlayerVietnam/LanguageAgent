"""Three complete tag sequences per program. All operators can mark every token."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from experiments.roles.actors import skills
from experiments.roles.program import Program, bindings
from experiments.roles.transport import require
from languageagent.evidence import fingerprint

from .codec import render

GRAPHS = ("replicas", "specialists", "cascade")
ROOT_PLAN = Program("replicas")
ROLES = {
    "replica": "Самостоятельно разметь документ.",
    "semantic": "Отвечай за выделение названий научных понятий в контексте автора.",
    "linguist": "Проверь синтаксические связи и полноту наименований. Разметь все термины текста.",
    "verifier": "Проверь обе разметки по исходному тексту. Можешь отметить и пропущенные ими упоминания. Дай окончательное решение.",
}


def conditions(learned):
    edited = Program("replicas", instruction=learned["gepa"])
    fixed = Program(**learned["fixed"])
    ours = Program(**learned["ours"])
    require(
        fixed.shape == "replicas" and fixed.pack == "off" and ours.shape in GRAPHS,
        "Wrong search space",
    )
    return {
        "base_three": (ROOT_PLAN, False),
        "gepa_three": (edited, False),
        "fixed": (fixed, False),
        "ours": (ours, False),
        "ours_hidden": (ours, True),
        "ours_no_skills": (Program(ours.shape, "off", ours.instruction), False),
        "ours_replicas": (Program("replicas", ours.pack, ours.instruction), False),
    }


class Team:
    def __init__(self, api, hints):
        self.api = api
        self.skills = skills()
        self.hints = hints

    def execute(self, program, view, phase, arm):
        require(
            phase in ("fit", "inner") and program.shape == "replicas",
            "Unexpected GEPA invocation",
        )
        return self.run(program, view, phase, arm)

    def run(self, program, view, phase, arm, masked=False):
        from ouroboros.subagents import (
            build_subagent_envelope,
            resolve_subagent_dispatch,
        )

        require(
            set(view) == {"id", "tokens"} and program.shape in GRAPHS,
            "Wrong task or graph",
        )
        uid = view["id"]
        graph = program.graph()
        parent = fingerprint([self.api.key, uid, phase, arm, masked, asdict(program)])[
            :24
        ]
        n = len(view["tokens"])

        def turn(node, previous=()):
            role = node.operator
            task_id = parent + "-" + node.id
            decision = resolve_subagent_dispatch(
                {
                    "task_id": task_id,
                    "parent_task_id": parent,
                    "requested_executor": "native",
                    "requested_model_lane": "main",
                    "role": role,
                },
                task_type="subagent",
            )
            require(
                not decision.blocked
                and decision.executor == "native"
                and decision.profile == "local_readonly_subagent",
                "Unapproved dispatch",
            )
            keys = bindings(role, program.pack)
            table = self.hints[uid] if node.id != "first" else None
            messages = render(
                view,
                instruction=program.instruction,
                hints=table,
                masked=masked and table is not None,
                skills=tuple(self.skills[name]["body"] for name in keys),
                role=ROLES[role],
                history=[r["output"] for r in previous],
            )
            event = {"phase": phase, "uid": uid, "arm": arm, "slot": node.id}
            answer = self.api.tag(event, messages, n, task_id=task_id)
            envelope = build_subagent_envelope(
                task_id=task_id,
                parent_task_id=parent,
                root_task_id=parent,
                depth=1,
                role=role,
                requested_lane="main",
                effective_lane=decision.lane.effective_lane,
                model=self.api.route["model"],
                executor="native",
                effective_executor=decision.executor,
                tool_profile=decision.profile,
                status="completed",
            )
            require(
                envelope["lineage"]["parent_task_id"] == parent,
                "Child escaped its task",
            )
            return {
                **answer,
                "skills": {key: self.skills[key]["hash"] for key in keys},
                "parent": parent,
                "task": task_id,
                "role": role,
                "slot": node.id,
                "earlier": [s["event"] for s in previous],
                "table": table is not None,
                "masked": masked and table is not None,
            }

        a, b, c = graph.nodes
        if ("first", "second") in graph.edges:
            first = turn(a)
            second = turn(b, (first,))
        else:
            with ThreadPoolExecutor(max_workers=2) as executor:
                left = executor.submit(turn, a)
                right = executor.submit(turn, b)
                first, second = left.result(), right.result()
        last = turn(c, (first, second))
        return {
            "id": uid,
            "program": asdict(program),
            "masked": masked,
            "decisions": [first, second, last],
            "output": last["output"],
            "invalid": 0,
        }
