import pytest

from tapeaudit.compare import MalformedInputError, compare_loan, compare_rows
from tapeaudit.fields import load_rules

DOC = {
    "loan_id": "LN1",
    "vin": "1M8GDM9AXKP042788",
    "origination_date": "2023-04-05",
    "original_balance": 20000.00,
    "current_balance": 15000.00,
    "apr": 0.0649,
    "term": 60,
    "fico": 701,
    "state": "TX",
    "amount_financed": 19500.00,
    "vehicle_value": 20000.00,
    "ltv": 0.975,
}


def row(**changes):
    base = {k: v for k, v in DOC.items() if k != "vehicle_value"}
    return {**base, **changes}


def by_field(exceptions):
    return {e.field: e for e in exceptions}


def test_identical_row_has_no_exceptions():
    assert compare_loan(row(), DOC) == []


def test_balance_difference_of_forty_cents_is_not_an_exception():
    assert compare_loan(row(current_balance=15000.40), DOC) == []


def test_balance_difference_of_one_dollar_one_cent_is_an_exception():
    found = by_field(compare_loan(row(current_balance=15001.01), DOC))
    assert found["current_balance"].rule == "abs_tol"
    assert found["current_balance"].difference == 1.01


def test_exactly_one_dollar_is_inside_tolerance():
    assert compare_loan(row(current_balance=14999.00), DOC) == []


def test_apr_transposition_is_abs_tol_exception():
    found = by_field(compare_loan(row(apr=0.0694), DOC))
    assert list(found) == ["apr"]
    assert found["apr"].rule == "abs_tol"
    assert found["apr"].difference == pytest.approx(0.0045)
    assert (found["apr"].tape_value, found["apr"].file_value) == ("0.0694", "0.0649")


def test_apr_rounding_inside_tolerance_passes():
    assert compare_loan(row(apr=0.06494), DOC) == []


def test_fico_must_match_exactly():
    found = by_field(compare_loan(row(fico=699), DOC))
    assert found["fico"].rule == "exact" and found["fico"].difference == -2


def test_text_fields_from_csv_compare_as_strings():
    assert compare_loan(row(fico="701", term="60", state=" TX"), DOC) == []
    found = by_field(compare_loan(row(state="OK"), DOC))
    assert found["state"].difference is None


def test_ltv_is_recomputed_from_the_file_within_half_a_point():
    assert compare_loan(row(ltv=0.979), DOC) == []
    found = by_field(compare_loan(row(ltv=0.9801), DOC))
    assert found["ltv"].rule == "recomputed"
    assert found["ltv"].file_value == "0.975"


@pytest.mark.parametrize("blank", ["", "  ", "n/a", None])
def test_blank_or_non_numeric_tape_ltv_is_an_exception_not_a_crash(blank):
    found = by_field(compare_loan(row(ltv=blank), DOC))
    assert set(found) == {"ltv"}
    assert found["ltv"].rule == "recomputed"
    assert found["ltv"].difference is None
    assert found["ltv"].file_value == "0.975"


@pytest.mark.parametrize("vehicle_value", [0, "0", "", "unknown"])
def test_loan_file_that_cannot_recompute_ltv_is_an_exception(vehicle_value):
    doc = {**DOC, "vehicle_value": vehicle_value}
    found = by_field(compare_loan(row(), doc))
    assert set(found) == {"ltv"}
    assert found["ltv"].difference is None


def test_blank_numeric_tape_fields_are_exceptions():
    found = by_field(compare_loan(row(apr="", current_balance="", fico=""), DOC))
    assert {"apr", "current_balance", "fico"} <= set(found)


def test_missing_loan_file_field_names_the_loan_and_field():
    doc = {k: v for k, v in DOC.items() if k != "vehicle_value"}
    message = r"loan file for loan LN1 has no field 'vehicle_value'"
    with pytest.raises(MalformedInputError, match=message):
        compare_loan(row(), doc)
    doc = {k: v for k, v in DOC.items() if k != "apr"}
    with pytest.raises(MalformedInputError, match="'apr'"):
        compare_loan(row(), doc)


def test_missing_tape_column_names_the_loan_and_field():
    bad = {k: v for k, v in row().items() if k != "fico"}
    with pytest.raises(MalformedInputError, match=r"tape row for loan LN1 has no field 'fico'"):
        compare_loan(bad, DOC)


def test_vin_with_bad_check_digit_is_an_identifier_exception():
    found = by_field(compare_loan(row(vin="1M8GDM9AXLP042788"), DOC))
    assert found["vin"].rule == "identifier"


def test_valid_but_different_vin_is_an_exception():
    other = "11111111111111111"
    found = by_field(compare_loan(row(vin=other), DOC))
    assert found["vin"].file_value == DOC["vin"]


def test_compare_rows_sorts_and_requires_a_file_for_each_row():
    docs = {"LN1": DOC}
    rows = [row(apr=0.0694, fico=650)]
    found = compare_rows(rows, docs)
    assert [(e.loan_id, e.field) for e in found] == [("LN1", "apr"), ("LN1", "fico")]
    with pytest.raises(KeyError):
        compare_rows([row(loan_id="LN2")], docs)


def test_rules_load_with_explicit_tolerances():
    rules = load_rules()
    assert rules["current_balance"].tolerance == 1.0
    assert rules["apr"].tolerance == 0.0005
    assert rules["ltv"].tolerance == 0.005
    assert rules["vin"].kind == "identifier"


def test_unknown_rule_kind_is_rejected(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text("fields:\n  x: {rule: fuzzy}\n")
    with pytest.raises(ValueError):
        load_rules(path)


def test_exact_rule_compares_text_so_a_different_spelling_of_a_number_is_flagged():
    # Documented in tolerances.yaml: exact is string-based after trimming, so "60.0" is not "60".
    assert compare_loan(row(term=" 60 "), DOC) == []
    found = by_field(compare_loan(row(term="60.0"), DOC))
    assert found["term"].rule == "exact" and found["term"].difference == 0.0
