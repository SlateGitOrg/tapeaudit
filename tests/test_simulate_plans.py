from itertools import combinations
from math import comb

import numpy as np
import pytest

from tapeaudit.plans import TwoStagePlan, search_plan
from tapeaudit.simulate import exact_coverage, simulate_coverage, simulate_stratified_coverage


def test_coverage_of_both_bounds_is_at_least_95_percent(pool):
    apr_ids = set(pool.truth.loc[pool.truth["field"] == "apr", "loan_id"])
    flags = pool.tape["loan_id"].isin(apr_ids).to_numpy()
    cov = simulate_coverage(flags, n=295, runs=2000, seed=11)
    assert cov.true_exceptions == 96
    assert cov.hypergeom_coverage >= 0.95
    assert cov.binomial_coverage >= 0.95
    assert cov.hypergeom_mean_bound <= cov.binomial_mean_bound


def test_exact_coverage_is_tight_at_the_boundary():
    # Below the x = 0 bound (119) every sample covers; at D = 120 only the x = 0 sample
    # (probability just under alpha) fails, so coverage sits at 95%, not far above it.
    assert exact_coverage(12_000, 100, 295) == pytest.approx(1.0, abs=1e-9)
    assert 0.95 <= exact_coverage(12_000, 120, 295) < 0.951
    assert 0.95 <= exact_coverage(12_000, 190, 295) < 0.951  # just past the x = 1 bound (189)
    assert exact_coverage(12_000, 120, 295, alpha=0.0025) > 0.9975  # a wider bound is visible


def test_simulated_coverage_near_the_boundary_is_a_narrow_band():
    flags = np.zeros(12_000, dtype=bool)
    flags[np.random.default_rng(5).choice(12_000, size=120, replace=False)] = True
    cov = simulate_coverage(flags, n=295, runs=4000, seed=11)
    assert cov.true_exceptions == 120
    assert 0.94 <= cov.hypergeom_coverage <= 0.97  # exact value 0.9503, sd about 0.0035
    assert cov.binomial_coverage == 1.0  # Clopper-Pearson x pool (121.2) is the wider bound


def test_stratified_bonferroni_bound_covers_and_costs_more(pool):
    originator = pool.tape["originator"].to_numpy()
    flags = np.zeros(len(originator), dtype=bool)
    flags[np.random.default_rng(5).choice(len(flags), size=120, replace=False)] = True
    strat = simulate_stratified_coverage(flags, originator, n=295, runs=1000, seed=11)
    simple = simulate_coverage(flags, n=295, runs=1000, seed=11)
    assert strat.true_exceptions == 120
    assert strat.coverage >= 0.95
    assert strat.mean_bound > 2 * simple.hypergeom_mean_bound  # the price of four strata


def test_coverage_is_deterministic_for_a_seed():
    flags = np.zeros(1000, dtype=bool)
    flags[:20] = True
    a = simulate_coverage(flags, n=100, runs=200, seed=1)
    assert a == simulate_coverage(flags, n=100, runs=200, seed=1)


def test_zero_true_exceptions_always_covered():
    cov = simulate_coverage(np.zeros(500, dtype=bool), n=50, runs=100, seed=2)
    assert cov.hypergeom_coverage == 1.0 and cov.binomial_coverage == 1.0


def _brute(pool: int, bad: int, n1: int, c1: int, n2: int, c2: int) -> float:
    """Enumerate every pair (x1, x2) of stage counts with exact combinatorial weights."""
    total = comb(pool, n1)
    accept = 0.0
    for x1 in range(0, min(n1, bad) + 1):
        p1 = comb(bad, x1) * comb(pool - bad, n1 - x1) / total
        if x1 <= c1:
            accept += p1
        elif x1 <= c2:
            rest = comb(pool - n1, n2)
            for x2 in range(0, min(n2, bad - x1) + 1):
                if x1 + x2 <= c2:
                    accept += p1 * comb(bad - x1, x2) * comb(pool - n1 - (bad - x1), n2 - x2) / rest
    return accept


@pytest.mark.parametrize("bad", [10, 40, 150])
def test_acceptance_probability_matches_enumeration(bad):
    plan = TwoStagePlan(pool=400, n1=30, c1=0, n2=40, c2=2)
    assert plan.accept_probability(bad) == pytest.approx(_brute(400, bad, 30, 0, 40, 2), abs=1e-12)


def test_acceptance_probability_is_non_increasing():
    plan = TwoStagePlan(pool=12_000, n1=100, c1=0, n2=100, c2=2)
    probs = [p for _, p in plan.oc_curve(list(range(0, 600, 10)))]
    assert probs[0] == 1.0
    assert all(a >= b - 1e-15 for a, b in combinations(probs, 2))


def test_expected_sample_size_between_n1_and_n1_plus_n2():
    plan = TwoStagePlan(pool=12_000, n1=100, c1=0, n2=100, c2=2)
    assert plan.expected_sample_size(0) == 100
    assert 100 < plan.expected_sample_size(60) <= 200


def test_search_plan_meets_both_risks():
    plan = search_plan(12_000, good_count=30, bad_count=180)
    assert plan.accept_probability(30) >= 0.95
    assert plan.accept_probability(180) <= 0.05


def test_invalid_plans_rejected():
    with pytest.raises(ValueError):
        TwoStagePlan(pool=100, n1=60, c1=0, n2=60, c2=1)
    with pytest.raises(ValueError):
        TwoStagePlan(pool=100, n1=10, c1=3, n2=10, c2=1)
    with pytest.raises(ValueError):
        search_plan(100, 10, 5)
