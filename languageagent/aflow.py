"""Declarative AFlow search based on Zhang et al. (ICLR 2025), §4, eq. (3).

The code profile follows FoundationAgents/AFlow@3f45721, scripts/optimizer.py
and scripts/optimizer_utils/{data_utils,experience_utils,evaluation_utils}.py.
Callbacks supply the proposer, validation split, operators and evaluator.
"""

import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from math import exp, fsum, isfinite
from random import Random
from statistics import pstdev
from typing import Literal


@dataclass(frozen=True)
class Node:
    id: str
    operator: str
    prompt: str


@dataclass(frozen=True)
class Workflow:
    nodes: tuple[Node, ...]
    edges: tuple[tuple[str, str], ...]
    output: str

    def __post_init__(self) -> None:
        if not isinstance(self.nodes, tuple) or not isinstance(self.edges, tuple):
            raise TypeError("nodes and edges must be tuples")
        identifiers = []
        for node in self.nodes:
            if (
                not isinstance(node, Node)
                or not isinstance(node.id, str)
                or not node.id.strip()
                or not isinstance(node.operator, str)
                or not node.operator.strip()
                or not isinstance(node.prompt, str)
            ):
                raise ValueError("each node needs an id, operator and text prompt")
            identifiers.append(node.id)
        id_set = set(identifiers)
        if len(identifiers) != len(id_set):
            raise ValueError("duplicate workflow node")
        if not isinstance(self.output, str) or self.output not in id_set:
            raise ValueError("workflow output must be a node id")
        for edge in self.edges:
            if (
                not isinstance(edge, tuple)
                or len(edge) != 2
                or any(
                    not isinstance(endpoint, str) or endpoint not in id_set
                    for endpoint in edge
                )
            ):
                raise ValueError("every edge must connect two existing nodes")
        if len(set(self.edges)) != len(self.edges):
            raise ValueError("duplicate workflow edge")
        self.topological_order()
        predecessors = defaultdict(list)
        for source, target in self.edges:
            predecessors[target].append(source)
        contributing = set()
        pending = [self.output]
        while pending:
            node = pending.pop()
            if node not in contributing:
                contributing.add(node)
                pending.extend(predecessors[node])
        if contributing != id_set:
            raise ValueError("every workflow node must contribute to its output")

    def topological_order(self) -> tuple[str, ...]:
        """Return a deterministic execution order for the declared edges."""
        incoming = dict.fromkeys((node.id for node in self.nodes), 0)
        successors = defaultdict(list)
        for source, target in self.edges:
            incoming[target] += 1
            successors[source].append(target)
        ready = sorted(node for node, count in incoming.items() if count == 0)
        ordered = []
        while ready:
            current = ready.pop(0)
            ordered.append(current)
            for successor in sorted(successors[current]):
                incoming[successor] -= 1
                if incoming[successor] == 0:
                    ready.append(successor)
        if len(ordered) != len(incoming):
            raise ValueError("workflow must be acyclic")
        return tuple(ordered)

    def topology(
        self,
    ) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...], str]:
        """Identity of the graph for the prompt-only control."""
        return (
            tuple(sorted((node.id, node.operator) for node in self.nodes)),
            tuple(sorted(self.edges)),
            self.output,
        )

    def to_dict(self) -> dict:
        return {
            "nodes": [asdict(node) for node in self.nodes],
            "edges": [list(edge) for edge in self.edges],
            "output": self.output,
        }

    @classmethod
    def from_dict(cls, document: Mapping) -> "Workflow":
        if not isinstance(document, Mapping) or document.keys() != {
            "nodes",
            "edges",
            "output",
        }:
            raise ValueError("workflow must contain exactly nodes, edges and output")
        if not isinstance(document["nodes"], list) or not isinstance(
            document["edges"], list
        ):
            raise TypeError("serialized nodes and edges must be lists")
        nodes = []
        for item in document["nodes"]:
            if not isinstance(item, Mapping) or item.keys() != {
                "id",
                "operator",
                "prompt",
            }:
                raise ValueError(
                    "serialized node must contain exactly id, operator and prompt"
                )
            nodes.append(Node(**item))
        if any(not isinstance(edge, list) for edge in document["edges"]):
            raise ValueError("serialized edge must be a list")
        return cls(
            tuple(nodes),
            tuple(tuple(edge) for edge in document["edges"]),
            document["output"],
        )


@dataclass(frozen=True)
class Evaluation:
    score: float
    traces: tuple[dict, ...] = ()


@dataclass(frozen=True)
class Proposal:
    workflow: Workflow
    modification: str


@dataclass(frozen=True)
class AFlowConfig:
    top_k: int = 4
    max_rounds: int = 20
    max_proposals: int = 20
    validation_repeats: int = 5
    seed: int = 42
    selection: Literal["code", "paper"] = "code"

    def __post_init__(self) -> None:
        for key in ("max_rounds", "max_proposals"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in ("top_k", "validation_repeats"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if self.selection not in ("code", "paper"):
            raise ValueError("selection must be code or paper")


@dataclass(frozen=True)
class Round:
    id: int
    workflow: Workflow
    parent_id: int | None
    modification: str | None
    score: float
    score_std: float
    evaluations: tuple[Evaluation, ...]


@dataclass(frozen=True)
class Experience:
    parent_id: int
    child_id: int
    modification: str
    before: float
    after: float
    success: bool


@dataclass(frozen=True)
class ProposalContext:
    parent: Round
    successes: tuple[Experience, ...]
    failures: tuple[Experience, ...]
    traces: tuple[dict, ...]
    allowed_operators: tuple[str, ...]
    fixed_graph: bool


@dataclass(frozen=True)
class Attempt:
    parent_id: int
    pool: tuple[int, ...]
    probabilities: tuple[float, ...]
    modification: str
    status: Literal[
        "evaluated", "duplicate", "outside_fixed_graph", "operator_not_allowed"
    ]
    child_id: int | None = None


@dataclass(frozen=True)
class SearchResult:
    best: Round
    rounds: tuple[Round, ...]
    attempts: tuple[Attempt, ...]
    experiences: tuple[Experience, ...]
    config: AFlowConfig
    allowed_operators: tuple[str, ...]
    fixed_graph: bool

    def to_dict(self) -> dict:
        """Return a JSON-ready run log with the selected graph."""
        return {
            "schema": "languageagent-aflow/1",
            "config": asdict(self.config),
            "allowed_operators": list(self.allowed_operators),
            "fixed_graph": self.fixed_graph,
            "best_round": self.best.id,
            "best_workflow": self.best.workflow.to_dict(),
            "rounds": [
                {**asdict(row), "workflow": row.workflow.to_dict()}
                for row in self.rounds
            ],
            "attempts": [asdict(row) for row in self.attempts],
            "experiences": [asdict(row) for row in self.experiences],
        }


def _score(value: float) -> float:
    if type(value) not in (float, int) or not 0 <= value <= 1 or not isfinite(value):
        raise ValueError("evaluation score must be a number in [0, 1]")
    return float(value)


def mixed_probabilities(
    scores: Sequence[float], selection: Literal["code", "paper"] = "code"
) -> tuple[float, ...]:
    """AFlow eq. (3), with source-code or published §4 settings."""
    values = tuple(_score(score) for score in scores)
    if not values:
        raise ValueError("selection needs at least one score")
    if selection == "code":
        alpha, mixture, scale = 0.2, 0.3, 100
    elif selection == "paper":
        alpha, mixture, scale = 0.4, 0.2, 1
    else:
        raise ValueError("selection must be code or paper")
    scaled = tuple(score * scale for score in values)
    maximum = max(scaled)
    weights = tuple(exp(alpha * (score - maximum)) for score in scaled)
    total = fsum(weights)
    return tuple(
        mixture / len(values) + (1 - mixture) * weight / total for weight in weights
    )


def _rank(rounds: Sequence[Round]) -> list[Round]:
    # Score ties use earlier round IDs, as in grouped author results.
    return sorted(rounds, key=lambda row: (-row.score, row.id))


def _pool(rounds: Sequence[Round], config: AFlowConfig) -> list[Round]:
    ranked = _rank(rounds)
    selected = ranked[: config.top_k]
    if config.selection == "paper" and rounds[0] not in selected:
        selected.append(rounds[0])
    return selected


def _evaluate(
    workflow: Workflow,
    evaluate: Callable[[Workflow, int], Evaluation],
    config: AFlowConfig,
    identifier: int,
    parent_id: int | None = None,
    modification: str | None = None,
) -> Round:
    evaluations = []
    for repeat in range(config.validation_repeats):
        run = evaluate(workflow, repeat)
        if not isinstance(run, Evaluation):
            raise TypeError("evaluate must return an Evaluation")
        score = _score(run.score)
        if not isinstance(run.traces, tuple) or any(
            not isinstance(row, dict) for row in run.traces
        ):
            raise ValueError("evaluation traces must be a tuple of JSON objects")
        try:
            traces = tuple(
                json.loads(json.dumps(run.traces, ensure_ascii=False, allow_nan=False))
            )
        except (TypeError, ValueError) as error:
            raise ValueError("evaluation traces must be finite JSON values") from error
        evaluations.append(Evaluation(score, traces))
    scores = [run.score for run in evaluations]
    return Round(
        identifier,
        workflow,
        parent_id,
        modification,
        fsum(scores) / len(scores),
        pstdev(scores),
        tuple(evaluations),
    )


def _context(
    parent: Round,
    experiences: list[Experience],
    log_rng: Random,
    allowed_operators: tuple[str, ...],
    fixed_graph: bool,
) -> ProposalContext:
    trace_population = [row for run in parent.evaluations for row in run.traces]
    selected_traces = log_rng.sample(trace_population, min(3, len(trace_population)))
    return ProposalContext(
        replace(
            parent,
            evaluations=tuple(Evaluation(run.score) for run in parent.evaluations),
        ),
        tuple(row for row in experiences if row.success),
        tuple(row for row in experiences if not row.success),
        tuple(deepcopy(selected_traces)),
        allowed_operators,
        fixed_graph,
    )


def search(
    initial: Workflow,
    propose: Callable[[ProposalContext], Proposal],
    evaluate: Callable[[Workflow, int], Evaluation],
    *,
    allowed_operators: Iterable[str],
    config: AFlowConfig = AFlowConfig(),
    fixed_graph: bool = False,
) -> SearchResult:
    """Search DAGs using untrusted proposals as data and an injected validator."""
    if (
        not isinstance(initial, Workflow)
        or not isinstance(config, AFlowConfig)
        or type(fixed_graph) is not bool
    ):
        raise ValueError(
            "expected a Workflow, an AFlowConfig and a boolean fixed_graph"
        )
    if isinstance(allowed_operators, str):
        raise TypeError("allowed_operators must be a collection of names")
    operator_names = tuple(allowed_operators)
    if not operator_names or any(
        not isinstance(name, str) or not name.strip() for name in operator_names
    ):
        raise ValueError("allowed_operators must contain nonempty names")
    operators = tuple(sorted(set(operator_names)))
    allowed = set(operators)
    if any(node.operator not in allowed for node in initial.nodes):
        raise ValueError("initial workflow uses an operator outside the allowed set")
    selection_rng, log_rng = Random(config.seed), Random(config.seed)
    rounds = [_evaluate(initial, evaluate, config, 1)]
    attempts: list[Attempt] = []
    experiences: list[Experience] = []
    children: dict[int, list[Experience]] = defaultdict(list)
    while len(rounds) - 1 < config.max_rounds and len(attempts) < config.max_proposals:
        pool = _pool(rounds, config)
        probabilities = mixed_probabilities(
            [row.score for row in pool], config.selection
        )
        parent = selection_rng.choices(pool, weights=probabilities, k=1)[0]
        context = _context(parent, children[parent.id], log_rng, operators, fixed_graph)
        proposal = propose(context)
        if (
            not isinstance(proposal, Proposal)
            or not isinstance(proposal.workflow, Workflow)
            or (
                not isinstance(proposal.modification, str)
                or not proposal.modification.strip()
            )
        ):
            raise ValueError(
                "propose must return a Proposal with a Workflow and nonempty modification"
            )
        pool_ids = tuple(row.id for row in pool)
        if any(
            item.modification == proposal.modification for item in children[parent.id]
        ):
            status = "duplicate"
        elif any(node.operator not in allowed for node in proposal.workflow.nodes):
            status = "operator_not_allowed"
        elif fixed_graph and proposal.workflow.topology() != initial.topology():
            status = "outside_fixed_graph"
        else:
            row = _evaluate(
                proposal.workflow,
                evaluate,
                config,
                len(rounds) + 1,
                parent.id,
                proposal.modification,
            )
            experience = Experience(
                parent.id,
                row.id,
                proposal.modification,
                parent.score,
                row.score,
                row.score > parent.score,
            )
            children[parent.id].append(experience)
            experiences.append(experience)
            rounds.append(row)
            attempts.append(
                Attempt(
                    parent.id,
                    pool_ids,
                    probabilities,
                    proposal.modification,
                    "evaluated",
                    row.id,
                )
            )
            continue
        attempts.append(
            Attempt(parent.id, pool_ids, probabilities, proposal.modification, status)
        )
    best = _rank(rounds)[0]
    return SearchResult(
        best,
        tuple(rounds),
        tuple(attempts),
        tuple(experiences),
        config,
        operators,
        fixed_graph,
    )
