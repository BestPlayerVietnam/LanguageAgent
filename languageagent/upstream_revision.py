"""Controlled access to the reviewed parts of the authors' implementations."""

import ast
import hashlib
import json
import os
from argparse import Namespace
from functools import lru_cache
from pathlib import Path
from types import CodeType, FunctionType

from modules.critic.qa_step import POSSIBLE_ANSWER, SEARCH_QUERY, critic_iter

SC_COMMIT = "f004ba863fe787fb1a61971d5bcb65dc71eba8ba"
SC_FILE = "code/utils_parse_answer.py"
SC_SHA256_LF = "42fdbbf51f11848a1e3b5440460461c0c9f4be8cad783f80cd83b12fb0f49179"
SC_FUNCTION = "two_stage_majority_voting"
CRITIC_COMMIT = "5cf70eb41cdaa1d8faa3e1265d95ee5792d49a53"
CRITIC_FILE = "CRITIC/src/qa/critic.py"
CRITIC_QUERY = "local_observations"


def _sc_path():
    override = os.getenv("LANGUAGEAGENT_NER_SC")
    if override:
        return Path(override) / SC_FILE
    project = Path(__file__).resolve().parents[1] / "modules" / "ner-sc"
    preferred = project / SC_FILE
    if preferred.is_file():
        return preferred
    local = os.getenv("LOCALAPPDATA")
    if local:
        fallback = Path(local) / "LanguageAgent" / "ner-sc" / SC_FILE
        if fallback.is_file():
            return fallback
    return preferred


def _unsupported_input(_value):
    raise TypeError("The bridge supplies already parsed prediction dictionaries")


@lru_cache(maxsize=1)
def _load_vote(source):
    """Compile only the one reviewed function, after verifying the full upstream blob."""
    if hashlib.sha256(source).hexdigest() != SC_SHA256_LF:
        raise ValueError(
            f"Xie SC source fingerprint mismatch. Use upstream {SC_COMMIT}"
        )
    tree = ast.parse(source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == SC_FUNCTION
    )
    scope = {
        "__builtins__": {
            item.__name__: item
            for item in (isinstance, int, list, type, TypeError, zip, sum, sorted)
        },
        "Namespace": Namespace,
        "json2dict": _unsupported_input,
    }
    module = ast.Module(body=[function], type_ignores=[])
    compiled = compile(module, f"Xie Zero-Shot-NER {SC_COMMIT}:{SC_FILE}", "exec")
    (body,) = (value for value in compiled.co_consts if isinstance(value, CodeType))
    defaults = tuple(ast.literal_eval(node) for node in function.args.defaults)
    return FunctionType(body, scope, SC_FUNCTION, defaults)


def _vote_from_checkout():
    path = _sc_path()
    try:
        source = path.read_bytes().replace(b"\r\n", b"\n")
    except FileNotFoundError as error:
        raise RuntimeError(
            f"Missing Xie SC checkout ({path}). Initialize modules/ner-sc "
            f"or set LANGUAGEAGENT_NER_SC to commit {SC_COMMIT}."
        ) from error
    return _load_vote(source)


def require_sc_source():
    """Fail before any sampling if the authors' code is unavailable or changed."""
    _vote_from_checkout()


def upstream_vote(predictions):
    """Feed prediction dictionaries to the pinned Xie two-stage voting function."""
    if (
        not isinstance(predictions, list)
        or not predictions
        or not all(
            isinstance(row, dict)
            and all(isinstance(label, str) for label in row.values())
            for row in predictions
        )
    ):
        raise ValueError(
            "SC expects a nonempty list of predicted mention-to-type dictionaries"
        )
    return _vote_from_checkout()(len(predictions), predictions)


class CriticSession:
    """Drive two structured NER phases through the actual upstream QA loop."""

    def __init__(self, question, draft, observations):
        self.draft = draft

        def local_evidence(query, *, topk):
            if query != CRITIC_QUERY or topk != 1:
                raise ValueError(
                    "CRITIC accepts only the one scheduled local observation"
                )
            return {
                "title": CRITIC_QUERY,
                "page": json.dumps(
                    observations, ensure_ascii=False, allow_nan=False, sort_keys=True
                ),
            }

        self._iteration = critic_iter(
            json.dumps(question, ensure_ascii=False, allow_nan=False),
            draft,
            prompt_critic="",
            google=local_evidence,
            use_tool=bool(observations),
            max_interaction=3,
        )
        # The graph has already selected and obtained evidence. Translate that step
        # to the author's search marker without an extra model call.
        next(self._iteration)
        self.prompt = self._iteration.send(f"{SEARCH_QUERY} {CRITIC_QUERY}")
        self.state = "critique"

    def _reply(self, text):
        try:
            self.prompt = self._iteration.send(text)
        except StopIteration as stop:
            self.state = "done"
            return stop.value
        return None

    def assess(self, detail):
        if self.state != "critique":
            raise RuntimeError("CRITIC critique is outside the scheduled step")
        if detail["correct"]:
            return self._reply(POSSIBLE_ANSWER + self.draft)
        # Keep an arbitrary critique string as data within the original completion.
        feedback = json.dumps(detail["feedback"], ensure_ascii=False)
        feedback = feedback.replace(">", "\\u003e").replace(":", "\\u003a")
        self._reply("Critique: " + feedback + "\n\n")
        self.state = "revision"
        return None

    def revise(self, raw):
        if self.state != "revision":
            raise RuntimeError("CRITIC revision is outside the scheduled step")
        result = self._reply(POSSIBLE_ANSWER + raw)
        if self.state != "done":
            raise RuntimeError("The CRITIC step did not return a final answer")
        return result
