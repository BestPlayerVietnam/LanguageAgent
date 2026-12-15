"""Declarative search with audited FoundationAgents/AFlow procedures.

The host supplies the proposer, validation split, operator registry and evaluator.
The pinned backend executes upstream selection, feedback, experience and repeated scoring.
"""

import ast
import asyncio
import datetime
import json
import logging
import os
import subprocess
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import exp, fsum, isfinite
from pathlib import Path
from random import Random
from statistics import pstdev
from tempfile import TemporaryDirectory
from types import CodeType, ModuleType, SimpleNamespace
from typing import Any, Literal, Optional

from .checkout import git_environment

AFLOW_REVISION = "3f457218fc716093fe53f6df8a5d5e6379d66346"
_SOURCE_SHA256: dict[str, str] = {
    "LICENSE": "bce279a8f86499db0f9b1962884544108e4f81705d7c966ad59c66917b1131e5",
    "data_utils.py": "7db8befbc1ffd6fd41d2889077d692c56ea8d6de367a4d1c955c715c2f66e49c",
    "experience_utils.py": "b0fc7e5a93bb92efb154f241d7eb819bdf70fd1cf7754b3d849593eafd7daf9f",
    "evaluation_utils.py": "de5807e97e9a6a6203ee1a94c754d18c580af2546340129ad4f681ca1d8b0048",
}
_AUDITED = {
    "data_utils.py": (
        "DataUtils",
        {
            "__init__",
            "get_top_rounds",
            "select_round",
            "_compute_probabilities",
            "load_log",
            "get_results_file_path",
            "create_result_data",
            "save_results",
            "DEFAULT_ALPHA",
            "DEFAULT_LAMBDA",
            "DEFAULT_LOG_SAMPLES",
        },
    ),
    "experience_utils.py": (
        "ExperienceUtils",
        {
            "__init__",
            "load_experience",
            "check_modification",
            "create_experience_data",
            "update_experience",
        },
    ),
    "evaluation_utils.py": ("EvaluationUtils", {"__init__", "evaluate_graph"}),
}


def default_aflow_path() -> Path:
    override = os.getenv("LANGUAGEAGENT_AFLOW")
    if override:
        return Path(override)
    bundled = Path(__file__).resolve().parents[1] / "modules" / "aflow"
    if (bundled / "LICENSE").is_file():
        return bundled
    cache = (
        Path(os.getenv("LOCALAPPDATA", Path.home() / ".cache"))
        / "LanguageAgent"
        / "aflow"
    )
    return cache if cache.exists() else bundled


def _verified_source(repo, name):
    path = repo / ("scripts/optimizer_utils" if name != "LICENSE" else "") / name
    if not path.resolve().is_relative_to(repo):
        raise ValueError(f"AFlow source escaped its checkout: {name}")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != _SOURCE_SHA256[name]:
        raise ValueError(f"AFlow source differs from the pinned revision: {name}")
    return raw, str(path)


def _reviewed_class(repo, filename):
    raw, path = _verified_source(repo, filename)
    class_name, included = _AUDITED[filename]
    original = next(
        node
        for node in ast.parse(raw, filename=path).body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    selected = []
    for node in original.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in included
            or (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in included
            )
        ):
            selected.append(node)
    if len(selected) != len(included):
        raise ValueError(f"Missing reviewed AFlow definitions in {filename}")
    original.body = selected
    return compile(ast.Module(body=[original], type_ignores=[]), path, "exec")


def _bind(code, name, **globals_):
    # Only reviewed, hash-verified upstream definitions are executed. The
    # checkout's imports and all model-supplied code stay outside this boundary.
    exec(code, globals_)  # noqa: S102
    return globals_[name]


@dataclass(frozen=True)
class UpstreamAFlow:
    data_code: CodeType
    experience_code: CodeType
    evaluation_code: CodeType
    numpy: ModuleType

    def provenance(self):
        return {
            "backend": "foundationagents-aflow",
            "revision": AFLOW_REVISION,
            "sha256_lf": dict(_SOURCE_SHA256),
            "numpy": self.numpy.__version__,
        }

    @contextmanager
    def session(self, seed):
        with TemporaryDirectory(prefix="la-aflow-") as path:
            yield _UpstreamRun(self, Path(path), seed)


def load_aflow(repo=None) -> UpstreamAFlow:
    """Load exactly the audited upstream checkout, with its original MIT license."""
    path = Path(repo or default_aflow_path()).resolve()
    message = f"Expected AFlow {AFLOW_REVISION} at {path}. See docs/aflow-upstream.md."
    try:
        output = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel", "HEAD"],
            env=git_environment(),
            text=True,
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
        ).splitlines()
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(message) from error
    if (
        len(output) != 2
        or Path(output[0]).resolve() != path
        or output[1] != AFLOW_REVISION
    ):
        raise ValueError(message)
    _verified_source(path, "LICENSE")
    compiled = [_reviewed_class(path, filename) for filename in _AUDITED]
    try:
        import numpy
    except ImportError as error:
        raise RuntimeError(
            "Install NumPy in the LanguageAgent venv. See docs/aflow-upstream.md."
        ) from error
    return UpstreamAFlow(*compiled, numpy)


class _UpstreamRun:
    def __init__(self, engine, root, seed):
        self.root = root.resolve()
        self.workflows = self.root / "workflows"
        self.workflows.mkdir()
        self.results = []
        self.rankable = []
        # Instance-scoped RNGs, with the same original choice/sample routines.
        np = SimpleNamespace(**vars(engine.numpy))
        np.random = engine.numpy.random.RandomState(seed % 2**32)
        shared = {
            "json": json,
            "logger": logging.getLogger(__name__),
            "read_json_file": self._read,
            "write_json_file": self._write,
        }
        data_type = _bind(
            engine.data_code,
            "DataUtils",
            **shared,
            datetime=datetime,
            Path=Path,
            np=np,
            random=Random(seed),
            Any=Any,
            Dict=dict,
            List=list,
            Optional=Optional,
        )
        experience_type = _bind(
            engine.experience_code,
            "ExperienceUtils",
            **shared,
            os=os,
            defaultdict=defaultdict,
        )
        evaluation_type = _bind(
            engine.evaluation_code,
            "EvaluationUtils",
            Evaluator=self._evaluator,
        )
        self.data = data_type(str(self.root))
        # Already evaluated in LanguageAgent; no dataframe or second aggregation.
        self.data._load_scores = self._load_scores
        self.experience = experience_type(str(self.root))
        self.evaluation = evaluation_type(str(self.root))

    def _checked(self, path):
        path = Path(path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("AFlow transient path escaped its session")
        return path

    def _read(self, path, *, encoding):
        return json.loads(self._checked(path).read_text(encoding=encoding))

    def _write(self, path, data, *, encoding, indent):
        self._checked(path).write_text(
            json.dumps(
                data,
                ensure_ascii=False,
                indent=indent,
                allow_nan=False,
                default=datetime.datetime.isoformat,
            ),
            encoding=encoding,
        )

    def _load_scores(self, path=None, mode="Graph"):
        self.data.top_scores = sorted(
            self.rankable, key=lambda row: (-row["score"], row["round"])
        )
        return self.data.top_scores

    @staticmethod
    def _evaluator(*, eval_path):
        async def evaluate(dataset, run, config, directory, *, is_test):
            if is_test:
                raise ValueError("AFlow search cannot evaluate test data")
            # These two unused placeholders stay in the temporary upstream
            # object. Router owns all observed call/token/cost accounting.
            return run(), 0, 0

        return SimpleNamespace(graph_evaluate=evaluate)

    def evaluate(self, identifier, repeats, evaluate_once):
        directory = self.workflows / f"round_{identifier}"
        directory.mkdir()
        passes = iter(range(repeats))
        proxy = SimpleNamespace(
            dataset="languageagent",
            graph=lambda: evaluate_once(next(passes)),
            execute_llm_config=None,
            round=identifier,
            root_path=self.root,
            data_utils=self.data,
        )
        score = asyncio.run(
            self.evaluation.evaluate_graph(
                proxy,
                str(directory),
                repeats,
                self.results,
                initial=True,
            )
        )
        self.rankable.append({"round": identifier, "score": score})
        return score

    def parent(self, top_k):
        pool = sorted(
            self.data.get_top_rounds(top_k), key=lambda row: row["score"], reverse=True
        )
        probabilities = self.data._compute_probabilities(
            [row["score"] * 100 for row in pool]
        )
        return (
            self.data.select_round(pool)["round"],
            tuple(row["round"] for row in pool),
            tuple(float(value) for value in probabilities),
        )

    def traces(self, parent, entries):
        path = self.workflows / f"round_{parent}" / "log.json"
        self._write(path, entries, encoding="utf-8", indent=2)
        sampled = self.data.load_log(parent)
        return [json.loads(row) for row in sampled.split("\n\n")] if sampled else []

    def modification_allowed(self, parent, text):
        history = self.experience.load_experience()
        return self.experience.check_modification(history, text, parent)

    def record_experience(self, parent, child):
        item = self.experience.create_experience_data(
            {"round": parent.id, "score": parent.score},
            child.modification,
        )
        folder = self.workflows / f"round_{child.id}"
        self.experience.update_experience(str(folder), item, child.score)
        return item["succeed"]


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
    implementation: dict

    def to_dict(self) -> dict:
        """Return a JSON-ready run log with the selected graph."""
        return {
            "schema": "languageagent-aflow/1",
            "implementation": self.implementation,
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
    upstream: _UpstreamRun | None = None,
) -> Round:
    evaluations = []

    def evaluate_once(repeat):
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
        return score

    if upstream is None:
        scores = [evaluate_once(repeat) for repeat in range(config.validation_repeats)]
        mean = fsum(scores) / len(scores)
    else:
        mean = upstream.evaluate(identifier, config.validation_repeats, evaluate_once)
        scores = [run.score for run in evaluations]
    return Round(
        identifier,
        workflow,
        parent_id,
        modification,
        mean,
        pstdev(scores),
        tuple(evaluations),
    )


def _context(
    parent: Round,
    experiences: list[Experience],
    log_rng: Random,
    allowed_operators: tuple[str, ...],
    fixed_graph: bool,
    upstream: _UpstreamRun | None,
) -> ProposalContext:
    trace_population = [row for run in parent.evaluations for row in run.traces]
    selected_traces = (
        log_rng.sample(trace_population, min(3, len(trace_population)))
        if upstream is None
        else upstream.traces(parent.id, trace_population)
    )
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
    upstream: UpstreamAFlow | None = None,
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
    if upstream is not None and config.selection != "code":
        raise ValueError("The upstream backend requires the code profile")
    implementation = (
        upstream.provenance() if upstream is not None else {"backend": "reference"}
    )
    lifetime = upstream.session(config.seed) if upstream is not None else nullcontext()
    with lifetime as session:
        return _search(
            initial,
            propose,
            evaluate,
            config,
            fixed_graph,
            operators,
            session,
            implementation,
        )


def _search(
    initial, propose, evaluate, config, fixed_graph, operators, upstream, implementation
):
    allowed = set(operators)
    selection_rng, log_rng = Random(config.seed), Random(config.seed)
    rounds = [_evaluate(initial, evaluate, config, 1, upstream=upstream)]
    attempts: list[Attempt] = []
    experiences: list[Experience] = []
    children: dict[int, list[Experience]] = defaultdict(list)
    while len(rounds) - 1 < config.max_rounds and len(attempts) < config.max_proposals:
        if upstream is None:
            pool = _pool(rounds, config)
            probabilities = mixed_probabilities(
                [row.score for row in pool], config.selection
            )
            parent = selection_rng.choices(pool, weights=probabilities, k=1)[0]
            pool_ids = tuple(row.id for row in pool)
        else:
            chosen_id, pool_ids, probabilities = upstream.parent(config.top_k)
            parent = rounds[chosen_id - 1]
        context = _context(
            parent, children[parent.id], log_rng, operators, fixed_graph, upstream
        )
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
        duplicated = (
            any(
                item.modification == proposal.modification
                for item in children[parent.id]
            )
            if upstream is None
            else not upstream.modification_allowed(parent.id, proposal.modification)
        )
        if duplicated:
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
                upstream,
            )
            improved = (
                row.score > parent.score
                if upstream is None
                else upstream.record_experience(parent, row)
            )
            experience = Experience(
                parent.id,
                row.id,
                proposal.modification,
                parent.score,
                row.score,
                improved,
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
        implementation,
    )
