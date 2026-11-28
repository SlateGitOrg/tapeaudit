"""Compare tape rows with loan-file documents and emit exceptions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from tapeaudit import vin as vin_check
from tapeaudit.fields import FieldRule, load_rules

EXCEPTION_COLUMNS = ("loan_id", "field", "tape_value", "file_value", "rule", "difference")


@dataclass(frozen=True)
class LoanException:
    loan_id: str
    field: str
    tape_value: str
    file_value: str
    rule: str
    difference: float | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class MalformedInputError(ValueError):
    """A tape row or loan file lacks a field the rules need; the audit cannot compare it."""


def _field(source: Mapping[str, Any], name: str, where: str, loan_id: str) -> Any:
    try:
        return source[name]
    except KeyError:
        raise MalformedInputError(f"{where} for loan {loan_id} has no field {name!r}") from None


def _text(value: Any) -> str:
    return str(value).strip()


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _numeric_difference(tape: Any, file: Any) -> float | None:
    a, b = _as_float(tape), _as_float(file)
    return None if a is None or b is None else round(a - b, 9)


def _check_field(
    rule: FieldRule, tape: Any, doc: Mapping[str, Any], loan_id: str
) -> tuple[Any, float | None] | None:
    """Return (file value, difference) when the field is an exception, else None."""

    def file_field(name: str) -> Any:
        return _field(doc, name, "loan file", loan_id)

    if rule.kind == "exact":
        file = file_field(rule.field)
        if _text(tape) == _text(file):
            return None
        return file, _numeric_difference(tape, file)
    if rule.kind == "abs_tol":
        file = file_field(rule.field)
        diff = _numeric_difference(tape, file)
        if diff is None:
            return (file, None) if _text(tape) != _text(file) else None
        return None if abs(diff) <= rule.tolerance else (file, diff)
    if rule.kind == "recomputed":
        numerator = file_field(rule.numerator or "")
        denominator = file_field(rule.denominator or "")
        top, bottom = _as_float(numerator), _as_float(denominator)
        if top is None or not bottom:  # file cannot support a recomputation: report it
            return f"{_text(numerator)}/{_text(denominator)}", None
        file = top / bottom
        reported = _as_float(tape)
        if reported is None:  # blank or non-numeric tape value is itself the defect
            return round(file, 6), None
        diff = round(reported - file, 9)
        return None if abs(diff) <= rule.tolerance else (round(file, 6), diff)
    # identifier: the tape VIN must itself be valid and equal the VIN in the file
    file = file_field(rule.field)
    if vin_check.problem(_text(tape)) is None and _text(tape).upper() == _text(file).upper():
        return None
    return file, None


def compare_loan(
    tape_row: Mapping[str, Any],
    doc: Mapping[str, Any],
    rules: Mapping[str, FieldRule] | None = None,
) -> list[LoanException]:
    """Return one exception per field of the tape row that breaks its rule."""
    rules = load_rules() if rules is None else rules
    loan_id = _text(_field(tape_row, "loan_id", "tape row", "?"))
    found = []
    for name, rule in rules.items():
        result = _check_field(rule, _field(tape_row, name, "tape row", loan_id), doc, loan_id)
        if result is None:
            continue
        file_value, diff = result
        found.append(
            LoanException(
                loan_id=loan_id,
                field=name,
                tape_value=_text(tape_row[name]),
                file_value=_text(file_value),
                rule=rule.kind,
                difference=diff,
            )
        )
    return found


def compare_rows(
    rows: Iterable[Mapping[str, Any]],
    docs: Mapping[str, Mapping[str, Any]],
    rules: Mapping[str, FieldRule] | None = None,
) -> list[LoanException]:
    """Compare every row with its document (keyed by loan_id); a missing file is an error."""
    rules = load_rules() if rules is None else rules
    found: list[LoanException] = []
    for row in rows:
        loan_id = _text(_field(row, "loan_id", "tape row", "?"))
        if loan_id not in docs:
            raise KeyError(f"no loan file for {loan_id}")
        found.extend(compare_loan(row, docs[loan_id], rules))
    return sorted(found, key=lambda e: (e.loan_id, e.field))
