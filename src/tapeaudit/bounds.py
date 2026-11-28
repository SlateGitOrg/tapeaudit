"""Exact upper confidence bounds for exception rates and exception counts.

Binomial: one-sided Clopper-Pearson bound on a rate (infinite pool).
Hypergeometric: the largest number of exception loans D in a finite pool of N that is still
compatible with seeing x exceptions in a simple random sample of n, i.e. the largest D with
P(X <= x | N, D, n) > alpha. P(X <= x) falls as D grows, so the search is a bisection.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from scipy.stats import beta, hypergeom


def _check(x: int, n: int, alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if n < 1 or not 0 <= x <= n:
        raise ValueError("need 0 <= x <= n and n >= 1")


def clopper_pearson_upper(x: int, n: int, alpha: float = 0.05) -> float:
    """One-sided exact upper bound on the exception rate at confidence 1 - alpha."""
    _check(x, n, alpha)
    if x == n:
        return 1.0
    return float(beta.ppf(1 - alpha, x + 1, n - x))


def hypergeom_upper(x: int, n: int, pool: int, alpha: float = 0.05) -> int:
    """Largest exception-loan count D in a pool of N compatible with x exceptions in n."""
    _check(x, n, alpha)
    if n > pool:
        raise ValueError("sample larger than pool")
    lo, hi = x, pool  # D = x is always compatible: P(X <= x | D = x) = 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if hypergeom.cdf(x, pool, mid, n) > alpha:
            lo = mid
        else:
            hi = mid - 1
    return lo


def target_count(pool: int, target_rate: float) -> int:
    """Number of exception loans a target rate allows: the bound must be below this."""
    return math.ceil(round(target_rate * pool, 9))


def min_sample_binomial(
    target_rate: float, alpha: float = 0.05, max_exceptions: int = 0, limit: int = 10**7
) -> int:
    """Smallest n whose Clopper-Pearson bound at max_exceptions is below target_rate."""

    def ok(n: int) -> bool:
        return clopper_pearson_upper(max_exceptions, n, alpha) < target_rate

    lo, hi = max_exceptions + 1, max(2 * (max_exceptions + 1), 16)
    while not ok(hi):
        hi *= 2
        if hi > limit:
            raise ValueError("no sample size reaches the target")
    return _first_true(ok, lo, hi)


def min_sample_hypergeom(
    pool: int, target_rate: float, alpha: float = 0.05, max_exceptions: int = 0
) -> int:
    """Smallest n certifying fewer than target_rate x pool exception loans at 1 - alpha."""
    limit = target_count(pool, target_rate)

    def ok(n: int) -> bool:
        return hypergeom_upper(max_exceptions, n, pool, alpha) < limit

    if not ok(pool):
        raise ValueError("even a census cannot certify this target")
    return _first_true(ok, max_exceptions + 1, pool)


def _first_true(ok, lo: int, hi: int) -> int:
    """Smallest n in [lo, hi] with ok(n), assuming ok is monotone and ok(hi) holds."""
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def stratified_upper(strata: Sequence[tuple[int, int, int]], alpha: float = 0.05) -> int:
    """Pool bound from (pool_h, sampled_h, exceptions_h) per stratum, Bonferroni at alpha / K.

    Each stratum gets a hypergeometric bound at alpha / K; their sum bounds the pool total
    with confidence at least 1 - alpha.
    """
    if not strata:
        raise ValueError("no strata")
    per = alpha / len(strata)
    return sum(hypergeom_upper(x, n, pool_h, per) for pool_h, n, x in strata)
