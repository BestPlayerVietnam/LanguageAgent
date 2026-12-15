"""Per-arm experiment budgets and corpus-free GEPA call accounting."""

import argparse
import json
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .optimize import ARMS, CONTROLS, SEARCH_ARMS, VERIFIED_ARMS

DEFAULT_RATES = (0.10, 0.15)
# Pinned GEPA 0.1.4 default EpochShuffledBatchSampler pads each epoch to this size.
MINIBATCH_SIZE = 3
GRAPH_ARMS = ("aflow_fixed", "aflow_structural")
TOOL_ARMS = ("tool_direct", "tool_hidden", "tool_visible", "tool_routed")
SEARCH = frozenset((*SEARCH_ARMS, "one_edit", *GRAPH_ARMS, *TOOL_ARMS))
ALL_ARMS = frozenset((*ARMS, *CONTROLS, "one_edit", *GRAPH_ARMS, *TOOL_ARMS))
PHASES = {"train": "search", "val": "search", "test": "application"}
DIMENSIONS = ("calls", "tokens", "usd")
MILLION = Decimal(1_000_000)


def money(value):
    if not isinstance(value, (int, float, str, Decimal)) or isinstance(value, bool):
        raise TypeError("USD must be a finite, nonnegative decimal")
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("USD must be a finite, nonnegative decimal") from None
    if not result.is_finite() or result < 0:
        raise ValueError("USD must be a finite, nonnegative decimal")
    return result


def count(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def price(prompt, completion, rates):
    return (
        Decimal(prompt) * money(rates[0]) + Decimal(completion) * money(rates[1])
    ) / MILLION


@dataclass(frozen=True)
class Limits:
    calls: int
    tokens: int
    usd: Decimal

    def __post_init__(self):
        count(self.calls, "calls")
        count(self.tokens, "tokens")
        object.__setattr__(self, "usd", money(self.usd))

    def as_dict(self):
        return {"calls": self.calls, "tokens": self.tokens, "usd": str(self.usd)}


def validate_arms(arms):
    arms = tuple(arms)
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= ALL_ARMS:
        raise ValueError("Specify each supported experimental arm at most once")
    return arms


@dataclass(frozen=True)
class BudgetPlan:
    arms: tuple[str, ...]
    total: Limits
    search: Limits
    application: Limits

    def __post_init__(self):
        object.__setattr__(self, "arms", validate_arms(self.arms))
        allocations = self.allocations()
        for name in DIMENSIONS:
            value = sum(getattr(item, name) for item in allocations.values())
            if value > getattr(self.total, name):
                raise ValueError(
                    f"Per-arm ceilings sum to {value} {name}, above the run ceiling"
                )

    @classmethod
    def uniform(cls, arms, *, total, search, application):
        return cls(tuple(arms), total, search, application)

    def allocations(self):
        zero = Limits(0, 0, 0)
        return {
            (arm, stage): limit
            for arm in self.arms
            for stage, limit in (
                ("search", self.search if arm in SEARCH else zero),
                ("application", self.application),
            )
        }

    def as_dict(self):
        allocations = self.allocations()
        return {
            "total": self.total.as_dict(),
            "arms": {
                arm: {
                    stage: allocations[arm, stage].as_dict()
                    for stage in ("search", "application")
                }
                for arm in self.arms
            },
        }


def unique_fields(pairs):
    values = {}
    for name, value in pairs:
        if name in values:
            raise ValueError(f"Duplicate budget-plan field: {name}")
        values[name] = value
    return values


def load_plan(path, arms, max_calls, usd):
    data = json.loads(
        Path(path).read_text(encoding="utf-8-sig"),
        parse_float=Decimal,
        object_pairs_hook=unique_fields,
    )
    if not isinstance(data, dict) or data.keys() != {
        "max_tokens",
        "search",
        "application",
    }:
        raise ValueError("Budget plan requires max_tokens, search, and application")
    for stage in ("search", "application"):
        if not isinstance(data[stage], dict) or data[stage].keys() != set(DIMENSIONS):
            raise ValueError(f"{stage} requires calls, tokens, and usd")
    total = Limits(
        count(max_calls, "max_calls", 1),
        count(data["max_tokens"], "max_tokens", 1),
        usd,
    )
    if not total.usd:
        raise ValueError("The global USD ceiling must be positive")
    return BudgetPlan.uniform(
        arms,
        total=total,
        search=Limits(**data["search"]),
        application=Limits(**data["application"]),
    )


class BudgetExceeded(RuntimeError):
    def __init__(
        self, *, arm, phase, scope, dimension, limit, spent, requested, moment
    ):
        self.arm = arm
        self.phase = phase
        self.stage = PHASES[phase]
        self.scope = scope
        self.dimension = dimension
        self.limit = limit
        self.spent = spent
        self.requested = requested
        self.moment = moment
        super().__init__(
            f"{scope} {self.stage} budget exhausted ({arm}, {dimension}, {moment})"
        )

    def as_dict(self):
        return {
            key: str(value) if isinstance(value, Decimal) else value
            for key, value in vars(self).items()
        }


@dataclass
class Account:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usd: Decimal = Decimal(0)
    unconfirmed_calls: int = 0
    unconfirmed_tokens: int = 0
    unconfirmed_usd: Decimal = Decimal(0)

    def charged(self):
        return Limits(
            self.calls,
            self.prompt_tokens + self.completion_tokens + self.unconfirmed_tokens,
            self.usd + self.unconfirmed_usd,
        )

    def reserve(self, tokens, usd):
        self.calls += 1
        self.unconfirmed_calls += 1
        self.unconfirmed_tokens += tokens
        self.unconfirmed_usd += usd

    def settle(self, reserved_tokens, reserved_usd, prompt, completion, usd):
        self.unconfirmed_calls -= 1
        self.unconfirmed_tokens -= reserved_tokens
        self.unconfirmed_usd -= reserved_usd
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.usd += usd

    def as_dict(self):
        return {
            "charged": self.charged().as_dict(),
            "reported": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "usd": str(self.usd),
            },
            "unconfirmed": {
                "calls": self.unconfirmed_calls,
                "tokens": self.unconfirmed_tokens,
                "usd": str(self.unconfirmed_usd),
            },
        }


@dataclass
class Attempt:
    arm: str
    phase: str
    held_tokens: int
    held_usd: Decimal
    settled: bool = field(default=False, init=False)


class BudgetTracker:
    """Reserve before transport; hold the reservation when billing data is missing."""

    def __init__(self, plan, rates=DEFAULT_RATES):
        self.plan = plan
        self.rates = tuple(money(r) for r in rates)
        self.allocations = plan.allocations()
        self.by_arm = {scope: Account() for scope in self.allocations}
        self.total = Account()

    def _accounts(self, attempt):
        key = attempt.arm, PHASES[attempt.phase]
        return (
            ("arm", self.by_arm[key], self.allocations[key]),
            ("run", self.total, self.plan.total),
        )

    @staticmethod
    def _check(attempt, scope, limit, spent, requested, moment):
        for dimension in DIMENSIONS:
            cap = getattr(limit, dimension)
            current = getattr(spent, dimension)
            charge = getattr(requested, dimension)
            if current + charge > cap:
                raise BudgetExceeded(
                    arm=attempt.arm,
                    phase=attempt.phase,
                    scope=scope,
                    dimension=dimension,
                    limit=cap,
                    spent=current,
                    requested=charge,
                    moment=moment,
                )

    def begin(self, arm, phase, prompt_reserve, completion_reserve):
        if arm not in self.plan.arms or phase not in PHASES:
            raise ValueError("Unbudgeted experimental arm or phase")
        count(prompt_reserve, "prompt token reservation")
        count(completion_reserve, "completion token reservation")
        tokens = prompt_reserve + completion_reserve
        usd = price(prompt_reserve, completion_reserve, self.rates)
        attempt = Attempt(arm, phase, tokens, usd)
        charges = Limits(1, tokens, usd)
        accounts = self._accounts(attempt)
        for scope, account, limit in accounts:
            self._check(
                attempt, scope, limit, account.charged(), charges, "before_send"
            )
        for _, account, _ in accounts:
            account.reserve(tokens, usd)
        return attempt

    def settle(self, attempt, usage):
        if attempt.settled:
            raise ValueError("Attempt usage was already settled")
        prompt = count(usage["prompt_tokens"], "reported prompt tokens")
        completion = count(usage["completion_tokens"], "reported completion tokens")
        usd = money(usage["cost"])
        accounts = self._accounts(attempt)
        for _, account, _ in accounts:
            account.settle(
                attempt.held_tokens, attempt.held_usd, prompt, completion, usd
            )
        attempt.settled = True
        zero = Limits(0, 0, 0)
        for scope, account, limit in accounts:
            self._check(attempt, scope, limit, account.charged(), zero, "after_usage")

    def snapshot(self):
        return {
            "limits": self.plan.as_dict(),
            "total": self.total.as_dict(),
            "arms": {
                arm: {
                    stage: self.by_arm[arm, stage].as_dict()
                    for stage in ("search", "application")
                }
                for arm in self.plan.arms
            },
        }


def pilot_feasibility(
    arms,
    train,
    val,
    test,
    steps,
    plan=None,
    candidates_per_document=(0, 1, 3, 5),
    *,
    max_calls=150,
    usd="0.25",
    prompt_tokens=None,
    completion_tokens=None,
    rates=DEFAULT_RATES,
):
    """Closed-form lower bound and full-candidate scenarios; no texts or model calls."""
    arms = validate_arms(arms)
    if set(arms).intersection((*GRAPH_ARMS, *TOOL_ARMS)):
        raise ValueError("GEPA call estimates do not apply to AFlow or tool pilots")
    for value, name in (
        (train, "train"),
        (val, "val"),
        (test, "test"),
        (steps, "steps"),
    ):
        count(value, name, 1)
    count(max_calls, "max_calls", 1)
    usd = money(usd)
    if plan is not None and plan.arms != arms:
        raise ValueError("Budget plan and feasibility arms differ")
    if (prompt_tokens is None) != (completion_tokens is None):
        raise ValueError(
            "Supply both an assumed prompt-token count and completion-token count"
        )
    if prompt_tokens is not None:
        count(prompt_tokens, "prompt tokens", 1)
        count(completion_tokens, "completion tokens")
    search_lower = {
        arm: (
            val + steps * (MINIBATCH_SIZE + 1)
            if arm in SEARCH_ARMS
            else train + 1
            if arm == "one_edit"
            else 0
        )
        for arm in arms
    }
    apply_lower = {arm: test for arm in arms}
    overall_calls = plan.total.calls if plan else max_calls
    overall_usd = plan.total.usd if plan else usd
    allocations = plan.allocations() if plan else {}

    def evaluate(per_arm):
        stages = ("search", "application")
        totals = {
            stage: sum(row[stage] for row in per_arm.values()) for stage in stages
        }
        total_calls = sum(totals.values())
        exceeded = []
        if total_calls > overall_calls:
            exceeded.append("run:calls")
        for arm, row in per_arm.items():
            for stage, calls in row.items():
                cap = allocations.get((arm, stage))
                if cap and calls > cap.calls:
                    exceeded.append(f"{arm}:{stage}:calls")
        return {
            "calls": total_calls,
            "stage_calls": totals,
            "arm_stage_calls": per_arm,
            "call_limits_exceeded": exceeded,
            "fits_call_limits": not exceeded,
        }

    lower = evaluate(
        {
            arm: {"search": search_lower[arm], "application": apply_lower[arm]}
            for arm in arms
        }
    )
    scenarios = []
    for candidates in candidates_per_document:
        count(candidates, "verification candidates per document")
        for accepted in sorted({0, steps}):
            predictions = val + steps * 2 * MINIBATCH_SIZE + accepted * val
            counts = {}
            for arm in arms:
                multiplier = 1 + candidates if arm in VERIFIED_ARMS else 1
                searches = (
                    predictions * multiplier + steps
                    if arm in SEARCH_ARMS
                    else search_lower[arm]
                )
                counts[arm] = {"search": searches, "application": test * multiplier}
            scenario = evaluate(counts)
            scenario.update(
                candidates_per_verified_document=candidates,
                accepted_proposals_per_gepa=accepted,
                verification_calls=sum(
                    candidates * (test + (predictions if arm in SEARCH_ARMS else 0))
                    for arm in arms
                    if arm in VERIFIED_ARMS
                ),
            )
            if prompt_tokens is not None:
                tokens = prompt_tokens + completion_tokens
                per_call = price(prompt_tokens, completion_tokens, rates)
                exceeded = []
                total_tokens = scenario["calls"] * tokens
                total_usd = scenario["calls"] * per_call
                if total_usd > overall_usd:
                    exceeded.append("run:usd")
                if plan and total_tokens > plan.total.tokens:
                    exceeded.append("run:tokens")
                for arm, row in counts.items():
                    for stage, calls in row.items():
                        cap = allocations.get((arm, stage))
                        if cap and calls * tokens > cap.tokens:
                            exceeded.append(f"{arm}:{stage}:tokens")
                        if cap and calls * per_call > cap.usd:
                            exceeded.append(f"{arm}:{stage}:usd")
                scenario.update(
                    assumed_total_tokens=total_tokens,
                    assumed_usd=str(total_usd),
                    token_and_usd_limits_exceeded=exceeded,
                    fits_all_modeled_limits=scenario["fits_call_limits"]
                    and not exceeded,
                )
            scenarios.append(scenario)
    return {
        "arms": list(arms),
        "train_documents": train,
        "validation_documents": val,
        "application_documents": test,
        "steps": steps,
        "gepa_minibatch_size": MINIBATCH_SIZE,
        "global_call_limit": overall_calls,
        "global_usd_limit": str(overall_usd),
        "budget_plan": plan.as_dict() if plan else None,
        "lower_bound": lower,
        "scenarios": scenarios,
        "token_assumptions": None
        if prompt_tokens is None
        else {
            "prompt_tokens_per_request": prompt_tokens,
            "completion_tokens_per_request": completion_tokens,
            "usd_per_million": [str(money(r)) for r in rates],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--one-edit", action="store_true", help="add the eighth (one-edit) comparison"
    )
    parser.add_argument("--train", type=int, default=4)
    parser.add_argument("--val", type=int, default=4)
    parser.add_argument(
        "--test", type=int, default=8, help="application document count only"
    )
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--max-calls", type=int, default=150)
    parser.add_argument("--usd", default="0.25")
    parser.add_argument("--budget-plan", type=Path)
    parser.add_argument("--candidates", type=int, nargs="+", default=(0, 1, 3, 5))
    parser.add_argument("--prompt-tokens", type=int)
    parser.add_argument("--completion-tokens", type=int)
    args = parser.parse_args()
    arms = (*ARMS, *CONTROLS, *(("one_edit",) if args.one_edit else ()))
    try:
        plan = (
            load_plan(args.budget_plan, arms, args.max_calls, args.usd)
            if args.budget_plan
            else None
        )
        output = pilot_feasibility(
            arms,
            args.train,
            args.val,
            args.test,
            args.steps,
            plan,
            args.candidates,
            max_calls=args.max_calls,
            usd=args.usd,
            prompt_tokens=args.prompt_tokens,
            completion_tokens=args.completion_tokens,
        )
    except (TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
