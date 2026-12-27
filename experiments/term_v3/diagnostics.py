"""Analysis on finalized predictions only. No path from this module to inference."""
from dataclasses import dataclass
from fractions import Fraction

from .branches import split_effect, validate


def edits(old, new, gold):
    return {
        "added_true": len((new - old) & gold),
        "removed_false": len((old - new) - gold),
        "removed_true": len((old - new) & gold),
        "added_false": len((new - old) - gold),
    }


def response_changes(panel, response, bit, gold):
    """True-vs-inverted observation. 'True' here means recorded, not correct."""
    picked = response.select(bit)
    inverse = response.select("N" if bit == "Y" else "Y")
    mixed = split_effect(panel, inverse, picked)
    # Components have disjoint support, so these four edit counts add exactly.
    return {
        "correct_observation": (panel.spans[panel.pivot] in gold) == (bit == "Y"),
        "anchor_component": edits(inverse, mixed[1, 0], gold),
        "other_components": edits(inverse, mixed[0, 1], gold),
        "all": edits(inverse, picked, gold),
    }


@dataclass(frozen=True)
class Counts:
    tp: int | Fraction
    predicted: int | Fraction
    actual: int

    def __post_init__(self):
        if not 0 <= self.tp <= min(self.actual, self.predicted):
            raise ValueError("Invalid counts")

    def __add__(self, other):
        return Counts(self.tp + other.tp, self.predicted + other.predicted,
                      self.actual + other.actual)

    def f1(self):
        return Fraction(2 * self.tp, self.predicted + self.actual)


def matched_null(panels, responses, bits, gold):
    """Exact mean COUNTS for a uniform permutation of observed bits in one doc.

    Pool counts over documents before evaluating the ratio. This estimand is
    distinct from mean F1 over permutations. No random assignment is sampled.
    All gold spans, including those outside the catalog, stay in the denominator.
    """
    if not len(panels) == len(responses) == len(bits):
        raise ValueError("Mismatched panels, interventions and observations")
    if not panels:
        return Counts(0, 0, len(gold)), Counts(0, 0, len(gold))
    actual_tp = actual_size = 0
    null_tp = null_size = Fraction(0)
    p_yes = Fraction(bits.count("Y"), len(bits))
    last_end = 0
    for panel, response, bit in zip(panels, responses, bits, strict=True):
        if panel.spans[0][0] < last_end:
            raise ValueError("Overlapping or unordered groups")
        last_end = max(b for _, b in panel.spans)
        validate(panel, response.no, response.yes, "free")
        actual = response.select(bit)
        actual_tp += len(actual & gold)
        actual_size += len(actual)
        for outcome, weight in ((response.yes, p_yes), (response.no, 1 - p_yes)):
            null_tp += weight * len(outcome & gold)
            null_size += weight * len(outcome)
    return (Counts(actual_tp, actual_size, len(gold)),
            Counts(null_tp, null_size, len(gold)))


def uniform_question(panels, predictions, gold):
    """Compare the coordinator to a uniform choice among ALL questions.

    predictions[i][j] is a complete factual answer from the same pipeline
    run with pivot j for group i. Never reuse the bit from a different pivot.
    """
    selected_tp = selected_size = 0
    uniform_tp = uniform_size = Fraction(0)
    last_end = 0
    for panel, by_pivot in zip(panels, predictions, strict=True):
        n = len(panel.spans)
        if set(by_pivot) != set(range(n)) or panel.spans[0][0] < last_end:
            raise ValueError("Missing questions or overlapping groups")
        last_end = max(b for _, b in panel.spans)
        for pivot, output in by_pivot.items():
            validate(panel, output, output, "free")
            hit = len(output & gold)
            uniform_tp += Fraction(hit, n)
            uniform_size += Fraction(len(output), n)
            if pivot == panel.pivot:
                selected_tp += hit
                selected_size += len(output)
    return (Counts(selected_tp, selected_size, len(gold)),
            Counts(uniform_tp, uniform_size, len(gold)))
