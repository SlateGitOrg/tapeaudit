import json

import numpy as np

from tapeaudit import generate
from tapeaudit.audit import run_audit
from tapeaudit.compare import compare_rows
from tapeaudit.fields import load_rules
from tapeaudit.generate import APR_RATE, HOT_DEALER, generate_pool, write_loan_file


def test_census_recovers_exactly_the_planted_defects(pool, tmp_path):
    # Census: write a loan file for every loan into the scratch directory and read them back.
    files = tmp_path / "loanfiles"
    for doc in pool.documents:
        write_loan_file(doc, files)
    docs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(files.glob("*.json"))}
    tape = pool.tape.astype(str)
    found = compare_rows(tape.to_dict("records"), docs, load_rules())
    found_keys = {(e.loan_id, e.field) for e in found}
    truth_keys = set(zip(pool.truth["loan_id"], pool.truth["field"], strict=True))
    assert found_keys == truth_keys  # precision and recall 1.0
    assert len(found) == len(found_keys)


def test_rounding_differences_are_present_but_never_exceptions(pool):
    docs = {d["loan_id"]: d for d in pool.documents}
    found = compare_rows(pool.tape.astype(str).to_dict("records"), docs, load_rules())
    assert len(pool.rounding_loans) == 2400
    assert not [e for e in found if e.field == "current_balance"]


def test_pool_properties(pool):
    assert len(pool.tape) == 12_000
    assert pool.tape["originator"].nunique() == 4
    assert set(pool.tape["channel"]) == {"direct", "indirect-dealer"}
    counts = pool.truth["field"].value_counts()
    assert counts["apr"] == round(APR_RATE * 12_000)
    assert counts["vin"] == 36
    assert counts["ltv"] == 60
    fico_loans = pool.truth.loc[pool.truth["field"] == "fico", "loan_id"]
    assert set(pool.tape.set_index("loan_id").loc[fico_loans, "originator"]) == {"ORG-B"}


def test_hot_dealer_has_a_much_higher_apr_defect_rate(pool):
    apr_ids = set(pool.truth.loc[pool.truth["field"] == "apr", "loan_id"])
    flagged = pool.tape["loan_id"].isin(apr_ids)
    hot = pool.tape["dealer_group"] == HOT_DEALER
    other = pool.tape["dealer_group"].str.startswith("DLR-") & ~hot
    assert flagged[hot].mean() > 3 * flagged[other].mean()


def test_generation_is_deterministic():
    from tapeaudit.generate import generate_pool

    a, b = generate_pool(5, 500), generate_pool(5, 500)
    assert a.tape.equals(b.tape) and a.truth.equals(b.truth)
    assert not a.tape.equals(generate_pool(6, 500).tape)


def test_stratified_audit_end_to_end(pool):
    docs = {d["loan_id"]: d for d in pool.documents}
    result = run_audit(
        pool.tape.astype(str), docs.__getitem__, n=295, stratify="originator", seed=3
    )
    assert result.sampled == 295
    assert [s.stratum for s in result.strata] == ["ORG-A", "ORG-B", "ORG-C", "ORG-D"]
    assert sum(s.sampled for s in result.strata) == 295
    truth = set(zip(pool.truth["loan_id"], pool.truth["field"], strict=True))
    assert {(e.loan_id, e.field) for e in result.exceptions} <= truth
    again = run_audit(pool.tape.astype(str), docs.__getitem__, n=295, stratify="originator", seed=3)
    assert again.to_dict() == result.to_dict()
    assert np.isclose(sum(s.pool for s in result.strata), 12_000)


def test_apr_defect_count_is_exact_for_other_seeds_and_sizes():
    for seed, size in [(1, 1_000), (7, 2_500), (11, 4_000)]:
        pool = generate_pool(seed=seed, size=size)
        apr = pool.truth[pool.truth["field"] == "apr"]
        assert len(apr) == round(APR_RATE * size)


def test_apr_defect_is_replaced_when_no_transposition_exists(monkeypatch):
    # A loan whose APR cannot be transposed is skipped and another is drawn, so the count holds.
    real = generate.transpose_apr
    monkeypatch.setattr(
        generate, "transpose_apr", lambda a: None if round(a * 1e4) % 7 == 0 else real(a)
    )
    pool = generate_pool(seed=1, size=1_000)
    apr = pool.truth[pool.truth["field"] == "apr"]
    assert len(apr) == round(APR_RATE * 1_000) == 8
    assert apr["loan_id"].is_unique


def test_transpose_apr_returns_none_when_all_digits_are_equal():
    assert generate.transpose_apr(0.1111) is None
    assert generate.transpose_apr(0.0649) == 0.0694
