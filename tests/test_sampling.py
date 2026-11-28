import pytest

from tapeaudit.sampling import allocate, simple_sample, stratified_sample

SIZES = {"ORG-A": 4212, "ORG-B": 3595, "ORG-C": 2406, "ORG-D": 1787}


def test_allocation_sums_to_n_and_is_proportional():
    alloc = allocate(SIZES, 295)
    assert sum(alloc.values()) == 295
    assert alloc == {"ORG-A": 104, "ORG-B": 88, "ORG-C": 59, "ORG-D": 44}


def test_every_stratum_gets_at_least_one_loan():
    alloc = allocate({"big": 10_000, "tiny": 3, "small": 40}, 20)
    assert sum(alloc.values()) == 20
    assert alloc["tiny"] >= 1 and alloc["small"] >= 1


def test_largest_remainder_breaks_ties_by_label():
    alloc = allocate({"a": 5, "b": 5, "c": 5}, 4)
    assert alloc == {"a": 2, "b": 1, "c": 1}


def test_allocation_never_exceeds_stratum_size():
    alloc = allocate({"a": 2, "b": 100}, 50)
    assert alloc["a"] <= 2 and sum(alloc.values()) == 50


def test_allocation_rejects_n_below_the_number_of_strata():
    with pytest.raises(ValueError):
        allocate({"a": 10, "b": 20, "c": 30}, 2)


def test_allocation_rejects_n_above_the_pool():
    with pytest.raises(ValueError):
        allocate({"a": 5}, 1000)


def _pool(size=600):
    ids = [f"L{i:04d}" for i in range(size)]
    strata = [("X", "Y", "Z")[i % 3] if i % 7 else "W" for i in range(size)]
    return ids, strata


def test_same_seed_gives_identical_sample():
    ids, strata = _pool()
    a = stratified_sample(ids, strata, 60, seed=5)
    b = stratified_sample(ids, strata, 60, seed=5)
    assert a == b


def test_different_seed_gives_different_sample():
    ids, strata = _pool()
    assert stratified_sample(ids, strata, 60, 5).ids != stratified_sample(ids, strata, 60, 6).ids


def test_sample_counts_match_allocation():
    ids, strata = _pool()
    s = stratified_sample(ids, strata, 60, seed=1)
    assert len(s.ids) == len(set(s.ids)) == 60
    for label, count in s.allocation.items():
        assert sum(1 for v in s.stratum_of.values() if v == label) == count
    assert list(s.ids) == sorted(s.ids)


def test_simple_sample_has_one_stratum():
    ids, _ = _pool()
    s = simple_sample(ids, 25, seed=2)
    assert s.pool_sizes == {"all": 600} and len(s.ids) == 25


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        simple_sample(["a", "a", "b"], 2, 0)
