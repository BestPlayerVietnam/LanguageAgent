"""Adapted from microsoft/AutoSaddler, policies.py at 4e586e3. See LICENSE and UPSTREAM.md."""


def dominates(first: tuple[float, float], second: tuple[float, float]) -> bool:
    """Compare validated (mean score, mean USD cost) pairs."""
    first_score, first_cost = first
    second_score, second_cost = second
    return (
        first_score >= second_score
        and first_cost <= second_cost
        and (first_score > second_score or first_cost < second_cost)
    )


def pareto_front(summaries):
    """Nondominated identifiers in input order, including ties of different IDs.

    The caller validates identical development documents and supplies one aggregate
    pair per unique candidate instead of AutoSaddler evaluation objects.
    """
    return [
        candidate
        for candidate, summary in summaries.items()
        if not any(
            dominates(other_summary, summary) for other_summary in summaries.values()
        )
    ]
