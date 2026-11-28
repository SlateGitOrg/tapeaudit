import pytest

from tapeaudit import bounds


def test_clopper_pearson_known_values():
    assert round(bounds.clopper_pearson_upper(0, 299), 6) == 0.009969
    assert round(bounds.clopper_pearson_upper(0, 298), 6) == 0.010002


def test_clopper_pearson_all_exceptions_is_one():
    assert bounds.clopper_pearson_upper(10, 10) == 1.0


def test_minimum_binomial_sample_is_299():
    assert bounds.min_sample_binomial(0.01, 0.05) == 299


def test_minimum_binomial_sample_with_one_allowed_exception():
    n = bounds.min_sample_binomial(0.01, 0.05, max_exceptions=1)
    assert bounds.clopper_pearson_upper(1, n) < 0.01 <= bounds.clopper_pearson_upper(1, n - 1)


def test_hypergeometric_minimum_samples():
    assert bounds.min_sample_hypergeom(12_000, 0.01) == 295
    assert bounds.min_sample_hypergeom(2_000, 0.01) == 277


def test_hypergeometric_bounds_after_exceptions():
    assert bounds.hypergeom_upper(0, 295, 12_000) == 119
    assert bounds.hypergeom_upper(1, 295, 12_000) == 189
    assert bounds.hypergeom_upper(0, 294, 12_000) == 120


def test_hypergeometric_never_exceeds_scaled_clopper_pearson():
    for x in range(6):
        exact = bounds.hypergeom_upper(x, 295, 12_000)
        assert exact <= 12_000 * bounds.clopper_pearson_upper(x, 295)


def test_hypergeometric_bound_is_the_boundary_of_the_definition():
    from scipy.stats import hypergeom

    d = bounds.hypergeom_upper(2, 120, 3_000)
    assert hypergeom.cdf(2, 3_000, d, 120) > 0.05
    assert hypergeom.cdf(2, 3_000, d + 1, 120) <= 0.05


def test_census_bound_equals_observed_count():
    assert bounds.hypergeom_upper(7, 500, 500) == 7


def test_min_sample_is_the_first_n_that_works():
    n = bounds.min_sample_hypergeom(500, 0.02)
    assert bounds.hypergeom_upper(0, n, 500) < 10 <= bounds.hypergeom_upper(0, n - 1, 500)


def test_target_count_rounds_cleanly():
    assert bounds.target_count(12_000, 0.01) == 120
    assert bounds.target_count(2_000, 0.01) == 20


def test_single_stratum_matches_plain_bound():
    assert bounds.stratified_upper([(12_000, 295, 1)]) == bounds.hypergeom_upper(1, 295, 12_000)


def test_stratified_bound_sums_bonferroni_strata():
    strata = [(6_000, 150, 0), (4_000, 100, 1), (2_000, 45, 0)]
    expected = sum(bounds.hypergeom_upper(x, n, p, 0.05 / 3) for p, n, x in strata)
    assert bounds.stratified_upper(strata) == expected
    assert expected > bounds.hypergeom_upper(1, 295, 12_000)  # the price of stratifying


@pytest.mark.parametrize("args", [(-1, 10), (11, 10), (0, 0)])
def test_invalid_counts_rejected(args):
    with pytest.raises(ValueError):
        bounds.clopper_pearson_upper(*args)


def test_sample_larger_than_pool_rejected():
    with pytest.raises(ValueError):
        bounds.hypergeom_upper(0, 11, 10)


def test_stratified_bound_after_zero_exceptions_costs_about_six_times_the_simple_bound():
    allocation = [(4_212, 104, 0), (3_595, 88, 0), (2_406, 59, 0), (1_787, 44, 0)]
    stratified = bounds.stratified_upper(allocation)
    simple = bounds.hypergeom_upper(0, 295, 12_000)
    assert (simple, stratified) == (119, 680)
    assert 5.5 < stratified / simple < 6.0
