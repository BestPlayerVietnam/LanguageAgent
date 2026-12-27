"""The proposer is a treatment, never a sixth executor."""

from collections import Counter

SELF, TEACHER = "self", "teacher"
SERIES = (SELF, TEACHER)
EDITS = {"reflect": "fit", "graph_fixed": "aflow", "graph_structural": "aflow"}


def endpoints(config):
    return {**config["models"], TEACHER: config["teacher"]}


def cell_key(role, seed, series):
    return f"{role}-{seed}" if series == SELF else f"teacher-{role}-{seed}"


def cells(protocol):
    # Adjacent cells always use the same target, documents and search seed.
    series = SERIES if "teacher" in protocol["config"] else (SELF,)
    return {
        cell_key(role, seed, mode): (role, seed, mode)
        for role in protocol["config"]["models"]
        for seed in protocol["seeds"]
        for mode in series
    }


def identities(config, role, series):
    executor = config["models"][role]
    proposer = config["teacher"] if series == TEACHER else executor
    return {"series": series, "executor": executor, "proposer": proposer}


def check_roles(protocol, identity, stage, events):
    """Check the actual returned model and proposal counts before opening test."""
    counts = Counter()
    for event in events:
        kind = event["kind"]
        editing = kind in EDITS
        if editing:
            if stage != EDITS[kind] or event["phase"] != "train":
                raise ValueError("Mutation outside the search stage")
            counts[kind] += 1
        if not protocol["fixture"]:
            expected = identity["proposer" if editing else "executor"]
            if event["response"]["model"] != expected:
                raise ValueError("Wrong model for this operation")
    design = protocol["design"]
    expected_counts = {
        kind: design["steps" if kind == "reflect" else "aflow_steps"]
        for kind, owner in EDITS.items()
        if owner == stage
    }
    if counts != expected_counts:
        raise ValueError("Incomplete or unequal proposal counts")
