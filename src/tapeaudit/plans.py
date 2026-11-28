"""Two-stage acceptance sampling plans with exact operating characteristics.

Stage 1 draws n1 loans: accept when x1 <= c1, reject when x1 > c2, otherwise draw n2 more
(without replacement from the rest of the pool) and accept when x1 + x2 <= c2. Probabilities
are exact hypergeometric sums for a pool of N loans holding D exception loans.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import hypergeom


@dataclass(frozen=True)
class TwoStagePlan:
    pool: int
    n1: int
    c1: int
    n2: int
    c2: int

    def __post_init__(self) -> None:
        if not (0 <= self.c1 <= self.c2) or self.n1 < 1 or self.n2 < 0:
            raise ValueError("need 0 <= c1 <= c2, n1 >= 1, n2 >= 0")
        if self.n1 + self.n2 > self.pool:
            raise ValueError("plan samples more loans than the pool holds")

    def _first_stage(self, bad: int) -> tuple[float, np.ndarray]:
        """P(accept at stage 1) and P(x1 = k) for k in c1+1..c2."""
        accept = float(hypergeom.cdf(self.c1, self.pool, bad, self.n1))
        ks = np.arange(self.c1 + 1, self.c2 + 1)
        return accept, hypergeom.pmf(ks, self.pool, bad, self.n1)

    def accept_probability(self, bad: int) -> float:
        """Exact probability of acceptance when the pool holds `bad` exception loans."""
        if not 0 <= bad <= self.pool:
            raise ValueError("bad must be within the pool")
        accept, pmf = self._first_stage(bad)
        total = accept
        for k, p in zip(range(self.c1 + 1, self.c2 + 1), pmf, strict=True):
            if p == 0.0 or self.n2 == 0:
                continue
            total += float(p) * float(
                hypergeom.cdf(self.c2 - k, self.pool - self.n1, bad - k, self.n2)
            )
        return min(total, 1.0)

    def expected_sample_size(self, bad: int) -> float:
        """Average number of loans examined (n1, plus n2 when stage 2 is needed)."""
        accept, pmf = self._first_stage(bad)
        reject = float(hypergeom.sf(self.c2, self.pool, bad, self.n1))
        go_on = 1.0 - accept - reject
        return self.n1 + self.n2 * max(go_on, 0.0)

    def oc_curve(self, bad_counts: list[int] | None = None) -> list[tuple[int, float]]:
        """(D, acceptance probability) over the given counts, default 0..pool in 25 steps."""
        if bad_counts is None:
            step = max(1, self.pool // 25)
            bad_counts = list(range(0, self.pool + 1, step))
        return [(d, self.accept_probability(d)) for d in bad_counts]


def search_plan(
    pool: int,
    good_count: int,
    bad_count: int,
    producer_risk: float = 0.05,
    consumer_risk: float = 0.05,
    n_step: int = 25,
    n_max: int = 400,
) -> TwoStagePlan:
    """Cheapest two-stage plan, over a fixed coarse grid, that accepts a pool with `good_count`
    exception loans with probability >= 1 - producer_risk and one with `bad_count` with
    probability <= consumer_risk.

    "Cheapest" is the smallest expected sample size at `good_count` among the plans on the
    grid: n1 and n2 in steps of `n_step` up to `n_max`, and c1 <= c2 < 12. A finer plan outside
    the grid could be cheaper, and a request needing more than `n_max` loans or c2 >= 12 raises
    ValueError. Ties break on the smaller (n1, n2, c1, c2) so the answer is deterministic.
    """
    if not 0 <= good_count < bad_count <= pool:
        raise ValueError("need 0 <= good_count < bad_count <= pool")
    best: tuple[float, tuple[int, int, int, int]] | None = None
    for n1 in range(n_step, min(n_max, pool) + 1, n_step):
        for n2 in range(n_step, min(n_max, pool - n1) + 1, n_step):
            for c2 in range(0, 12):
                for c1 in range(0, c2 + 1):
                    plan = TwoStagePlan(pool, n1, c1, n2, c2)
                    if plan.accept_probability(bad_count) > consumer_risk:
                        continue
                    if plan.accept_probability(good_count) < 1 - producer_risk:
                        continue
                    key = (round(plan.expected_sample_size(good_count), 9), (n1, n2, c1, c2))
                    if best is None or key < best:
                        best = key
    if best is None:
        raise ValueError("no plan in the search grid meets both risks")
    n1, n2, c1, c2 = best[1]
    return TwoStagePlan(pool, n1, c1, n2, c2)
