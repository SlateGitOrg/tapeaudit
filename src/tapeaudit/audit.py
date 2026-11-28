"""Draw a sample from the tape, compare it with its loan files and tally exceptions."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from tapeaudit.compare import EXCEPTION_COLUMNS, LoanException, compare_rows
from tapeaudit.fields import FieldRule, load_rules
from tapeaudit.sampling import stratified_sample

ANY = "any field"


@dataclass
class StratumResult:
    stratum: str
    pool: int
    sampled: int
    exception_loans: dict[str, int]  # per field, plus ANY: loans with at least one exception


@dataclass
class AuditResult:
    seed: int
    stratify: str | None
    pool: int
    sampled: int
    alpha: float
    fields: list[str]
    strata: list[StratumResult]
    exceptions: list[LoanException] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "stratify": self.stratify,
            "pool": self.pool,
            "sampled": self.sampled,
            "alpha": self.alpha,
            "fields": self.fields,
            "strata": [vars(s) for s in self.strata],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> AuditResult:
        return cls(
            seed=raw["seed"],
            stratify=raw["stratify"],
            pool=raw["pool"],
            sampled=raw["sampled"],
            alpha=raw["alpha"],
            fields=list(raw["fields"]),
            strata=[StratumResult(**s) for s in raw["strata"]],
        )


def read_tape(path: Path) -> pd.DataFrame:
    """Read a tape CSV as text so no value is reformatted on the way in."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def run_audit(
    tape: pd.DataFrame,
    load_doc: Callable[[str], Mapping[str, Any]],
    n: int,
    stratify: str | None = None,
    seed: int = 0,
    alpha: float = 0.05,
    rules: Mapping[str, FieldRule] | None = None,
) -> AuditResult:
    """Sample n loans (optionally stratified by a tape column), compare, and tally."""
    rules = load_rules() if rules is None else rules
    ids = tape["loan_id"].tolist()
    strata = None if stratify is None else tape[stratify].tolist()
    sample = stratified_sample(ids, strata, n, seed)
    chosen = tape.set_index("loan_id", drop=False).loc[list(sample.ids)]
    docs = {loan_id: load_doc(loan_id) for loan_id in sample.ids}
    exceptions = compare_rows(chosen.to_dict("records"), docs, rules)
    per_stratum: dict[str, dict[str, set[str]]] = {
        label: {f: set() for f in [*rules, ANY]} for label in sample.pool_sizes
    }
    for exc in exceptions:
        bucket = per_stratum[sample.stratum_of[exc.loan_id]]
        bucket[exc.field].add(exc.loan_id)
        bucket[ANY].add(exc.loan_id)
    results = [
        StratumResult(
            stratum=label,
            pool=sample.pool_sizes[label],
            sampled=sample.allocation[label],
            exception_loans={f: len(v) for f, v in per_stratum[label].items()},
        )
        for label in sorted(sample.pool_sizes)
    ]
    return AuditResult(
        seed=seed,
        stratify=stratify,
        pool=len(ids),
        sampled=len(sample.ids),
        alpha=alpha,
        fields=list(rules),
        strata=results,
        exceptions=exceptions,
    )


def write_outputs(result: AuditResult, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    exceptions_path = out_dir / "exceptions.csv"
    frame = pd.DataFrame([e.as_dict() for e in result.exceptions], columns=list(EXCEPTION_COLUMNS))
    frame.to_csv(exceptions_path, index=False)
    return results_path, exceptions_path
