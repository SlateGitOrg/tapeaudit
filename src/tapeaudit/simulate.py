"""Coverage simulation: how often do the stated upper bounds cover the true exception count?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import hypergeom

from tapeaudit.bounds import clopper_pearson_upper, hypergeom_upper, stratified_upper
from tapeaudit.sampling import allocate


@dataclass(frozen=True)
class Coverage:
    runs: int
    sample_size: int
    pool: int
    true_exceptions: int
    alpha: float
    hypergeom_coverage: float
    binomial_coverage: float
    hypergeom_mean_bound: float
    binomial_mean_bound: float


def simulate_coverage(
    is_exception: np.ndarray, n: int, alpha: float = 0.05, runs: int = 2000, seed: int = 0
) -> Coverage:
    """Draw `runs` seeded simple random samples of n loans and score both bounds.

    The hypergeometric bound is on the pool exception count; the binomial one is the
    Clopper-Pearson rate bound times the pool size.
    """
    flags = np.asarray(is_exception, dtype=bool)
    pool, truth = len(flags), int(flags.sum())
    rng = np.random.default_rng(seed)
    hyper_cache: dict[int, int] = {}
    binom_cache: dict[int, float] = {}
    hyper_hits = binom_hits = 0
    hyper_sum = binom_sum = 0.0
    for _ in range(runs):
        x = int(flags[rng.choice(pool, size=n, replace=False)].sum())
        if x not in hyper_cache:
            hyper_cache[x] = hypergeom_upper(x, n, pool, alpha)
            binom_cache[x] = clopper_pearson_upper(x, n, alpha) * pool
        hyper_hits += hyper_cache[x] >= truth
        binom_hits += binom_cache[x] >= truth
        hyper_sum += hyper_cache[x]
        binom_sum += binom_cache[x]
    return Coverage(
        runs=runs,
        sample_size=n,
        pool=pool,
        true_exceptions=truth,
        alpha=alpha,
        hypergeom_coverage=hyper_hits / runs,
        binomial_coverage=binom_hits / runs,
        hypergeom_mean_bound=hyper_sum / runs,
        binomial_mean_bound=binom_sum / runs,
    )


def exact_coverage(pool: int, truth: int, n: int, alpha: float = 0.05) -> float:
    """Exact probability that the hypergeometric bound covers `truth` exception loans.

    Sums P(X = x | pool, truth, n) over every sample count x whose bound is at least truth;
    no simulation noise, so it shows how tight the bound is at that true count.
    """
    covered = 0.0
    for x in range(min(n, truth) + 1):
        if hypergeom_upper(x, n, pool, alpha) >= truth:
            covered += float(hypergeom.pmf(x, pool, truth, n))
    return covered


@dataclass(frozen=True)
class StratifiedCoverage:
    runs: int
    sample_size: int
    pool: int
    true_exceptions: int
    alpha: float
    coverage: float
    mean_bound: float


def simulate_stratified_coverage(
    is_exception: np.ndarray,
    strata: np.ndarray,
    n: int,
    alpha: float = 0.05,
    runs: int = 2000,
    seed: int = 0,
) -> StratifiedCoverage:
    """Score the stratified Bonferroni bound that the report prints over seeded audits.

    Each run draws a proportionally allocated stratified sample of n loans and applies
    `stratified_upper` to the per-stratum counts.
    """
    flags = np.asarray(is_exception, dtype=bool)
    labels = np.asarray(strata)
    members = {str(s): np.flatnonzero(labels == s) for s in sorted(set(labels.tolist()))}
    alloc = allocate({s: len(ix) for s, ix in members.items()}, n)
    truth = int(flags.sum())
    rng = np.random.default_rng(seed)
    cache: dict[tuple[int, ...], int] = {}
    hits = 0
    total = 0.0
    for _ in range(runs):
        counts = tuple(
            int(flags[rng.choice(members[s], size=alloc[s], replace=False)].sum()) for s in members
        )
        if counts not in cache:
            cache[counts] = stratified_upper(
                [(len(members[s]), alloc[s], x) for s, x in zip(members, counts, strict=True)],
                alpha,
            )
        hits += cache[counts] >= truth
        total += cache[counts]
    return StratifiedCoverage(runs, n, len(flags), truth, alpha, hits / runs, total / runs)
