"""Use gepa-ai/gepa 0.1.4 directly, without a custom action policy or local reranking."""

from .engine import log
from .task import BASE, document_f1, gold, public
from .verification import VERIFY

ARMS = ("llm", "gepa", "ouroboros", "ours")
CONTROLS = ("verified", "extract_only", "ouro_gepa")
SEARCH_ARMS = ("gepa", "ours", "extract_only", "ouro_gepa")
VERIFIED_ARMS = ("verified", "extract_only", "ours")


def base(task, verified=False):
    plan = {"instruction": BASE[task], "format": "span"}
    if verified:
        plan["verifier"] = VERIFY[task]
    return plan


def feedback(task, doc, row):
    return {
        "input": public(doc, task),
        "proposed": row["initial"],
        "verification": row["checks"],
        "predicted": row["output"],
        "expected": gold(doc, task),
        "score": row["score"],
    }


def one_edit(engine, train):
    """Assignment control. One application of GEPA's proposal signature, never re-selected."""
    from gepa.strategies.instruction_proposal import (
        InstructionProposalSignature as Proposal,
    )

    initial = base(engine.task)
    rows = engine.evaluate("one_edit", "train", initial, train)
    req = Proposal.prompt_renderer(
        {
            "current_instruction_doc": initial["instruction"],
            "dataset_with_feedback": [
                feedback(engine.task, d, r) for d, r in zip(train, rows)
            ],
        }
    )
    msgs = [{"role": "user", "content": req}] if isinstance(req, str) else req
    raw, _ = engine.api.call(msgs, "one_edit", "train", "edit", "reflect")
    revised = Proposal.output_extractor(raw)["new_instruction"]
    log(engine.folder / "search.jsonl", {"arm": "one_edit", "proposal": revised})
    return dict(initial, instruction=revised)


def gepa_search(engine, train, val, seed, steps, arm="gepa", *, trace_builder=feedback):
    import gepa
    from gepa.core.adapter import EvaluationBatch

    if arm not in SEARCH_ARMS:
        raise ValueError("Unsupported GEPA condition")
    task = engine.task
    val_ids = {d["id"] for d in val}
    train_ids = {d["id"] for d in train}
    if val_ids & train_ids:
        raise ValueError("Overlapping training and validation")
    initial = base(task, verified=arm in VERIFIED_ARMS)
    seed_candidate = {"instruction": BASE[task]}
    if arm == "ours":
        seed_candidate["verifier"] = VERIFY[task]
    proposals = []
    modules = []
    reflection_error = None

    class Adapter:
        propose_new_texts = None

        def batch_evaluate(self, items):
            # GEPA 0.1.4 batches both training rollouts and validation of an
            # accepted child. Its default batch adapter requests traces for both.
            return [
                self.evaluate(
                    batch,
                    candidate,
                    capture_traces=all(d["id"] in train_ids for d in batch),
                )
                for candidate, batch in items
            ]

        def evaluate(self, batch, candidate, capture_traces=False):
            roles = {"val" if d["id"] in val_ids else "train" for d in batch}
            if len(roles) != 1:
                raise ValueError("Mixed data sources")
            phase = roles.pop()
            if (capture_traces and phase != "train") or any(
                d["id"] not in train_ids | val_ids for d in batch
            ):
                raise ValueError("GEPA may only reflect on declared training documents")
            rows = engine.evaluate(arm, phase, dict(initial, **candidate), batch)
            scores = [document_f1(r) for r in rows]
            traces = (
                [
                    {"doc": d["id"], "feedback": trace_builder(task, d, r)}
                    for d, r in zip(batch, rows, strict=True)
                ]
                if capture_traces
                else None
            )
            return EvaluationBatch(
                outputs=[r["output"] for r in rows], scores=scores, trajectories=traces
            )

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            if not eval_batch.trajectories or any(
                t["doc"] not in train_ids for t in eval_batch.trajectories
            ):
                raise ValueError("Missing or non-training GEPA feedback")
            modules.append(list(components_to_update))
            return {
                name: [
                    {"module": name, "trace": trace["feedback"]}
                    for trace in eval_batch.trajectories
                ]
                for name in components_to_update
            }

    def reflect(request):
        nonlocal reflection_error
        # GEPA retries a failed batch per task even with raise_on_exception.
        # Do not send another request following an ambiguous provider failure.
        if reflection_error is not None:
            raise reflection_error
        msgs = (
            [{"role": "user", "content": request}]
            if isinstance(request, str)
            else request
        )
        try:
            raw, _ = engine.api.call(msgs, arm, "train", "edit", "reflect")
        except Exception as exc:
            reflection_error = exc
            raise
        proposals.append(raw)
        return raw

    def stop(state):
        if reflection_error is not None:
            raise reflection_error
        # The pinned adapter proposes one component per iteration (i starts at -1).
        if state.i + 1 != len(proposals):
            raise RuntimeError("GEPA iteration did not produce exactly one proposal")
        return len(proposals) >= steps

    result = gepa.optimize(
        seed_candidate=seed_candidate,
        trainset=train,
        valset=val,
        adapter=Adapter(),
        reflection_lm=reflect,
        seed=seed,
        candidate_selection_strategy="pareto",
        module_selector="round_robin",
        stop_callbacks=stop,
        skip_perfect_score=False,
        raise_on_exception=True,
        display_progress_bar=False,
    )
    log(
        engine.folder / "search.jsonl",
        {
            "arm": arm,
            "modules": modules,
            "proposals": proposals,
            "candidates": result.candidates,
            "parents": result.parents,
            "selection": "GEPA best_candidate",
            "best_idx": result.best_idx,
            "val_scores": result.val_aggregate_scores,
            "metric_calls": result.total_metric_calls,
        },
    )
    return dict(initial, **result.best_candidate)
