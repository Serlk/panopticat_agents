"""Private leave-one-objective-out diagnostics for eligible spending deltas.

Only the direction is public. Reporting the most extreme ratio would allow
reconstruction of an individual cost when all submissions are accepted.
"""

from fractions import Fraction

from . import lab_lifecycle, lab_metrics


class Extremes:
    """Sparse per-model costs of whole objectives, partitioned by outcome."""

    def __init__(self):
        self.count = [0, 0]
        self.ranges = {}

    def observe(self, amounts, accepted):
        y = int(accepted)
        self.count[y] += 1
        for pair, x in amounts.items():
            if x:
                k = pair, y
                n, low, high = self.ranges.get(k, (0, x, x))
                self.ranges[k] = n + 1, min(low, x), max(high, x)

    def sparse(self):
        return (
            sum(self.count) <= lab_metrics.MIN_OUTCOMES
            or self.count[1] <= lab_lifecycle.MIN_ACCEPTED
        )

    def bounds(self, pair):
        for y, total in enumerate(self.count):
            if not total:
                continue
            n, low, high = self.ranges.get((pair, y), (0, 0, 0))
            # A submission that never used this model still affects the
            # denominator. Its contribution to this numerator is zero.
            yield y, low if n == total else 0
            if high and (n < total or high != low):
                yield y, high


def _direct(previous, current, pair, before, after):
    for side, sign in ((previous, -1), (current, 1)):
        tokens = side.parts[pair]["tokens"]
        accepted = side.totals["accepted"]
        other = after if side is previous else before
        for y, x in side.extremes.bounds(pair):
            yield sign * (Fraction(tokens - x, accepted - y) - other)


def _weighted(previous, current, pair, before, after, accepted):
    # At fixed stratum and acceptance flag each difference is monotone in
    # removed spend. Recompute the affected weight on *either* deletion.
    tokens = after * accepted
    baseline = previous.parts[pair]["tokens"]
    for key, old in previous.cells.items():
        new = current.cells[key]
        row_tokens = Fraction(new.stage_total(pair), new.submitted)
        row_acceptance = Fraction(new.accepted, new.submitted)
        adjusted = (tokens - row_tokens) / (accepted - row_acceptance)
        for y, x in old.extremes.bounds(pair):
            yield adjusted - Fraction(baseline - x, previous.totals["accepted"] - y)
        factor = Fraction(old.submitted, new.submitted - 1)
        for y, x in new.extremes.bounds(pair):
            yield (tokens + factor * (row_tokens - x)) / (
                accepted + factor * (row_acceptance - y)
            ) - before


def direction(previous, current, pair, before, after, *, weighted_accepted=None):
    """Stress the original estimand; do not authorize a new comparison."""
    if weighted_accepted is None:
        if previous.extremes.sparse() or current.extremes.sparse():
            return "MINIMUM"
        values = _direct(previous, current, pair, before, after)
    else:
        if any(
            cell.extremes.sparse()
            for side in (previous, current)
            for cell in side.cells.values()
        ):
            return "MINIMUM"
        values = _weighted(previous, current, pair, before, after, weighted_accepted)
    if after == before:
        return "ZERO_CAN_MOVE" if any(values) else "ZERO"
    result = "SAME_SIGN"
    for value in values:
        if value == 0:
            result = "CAN_VANISH"
        elif (value > 0) != (after > before):
            return "CAN_REVERSE"
    return result
