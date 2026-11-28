"""Per-field comparison rules, loaded from tolerances.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import yaml

RULE_KINDS = ("exact", "abs_tol", "recomputed", "identifier")


@dataclass(frozen=True)
class FieldRule:
    field: str
    kind: str
    tolerance: float = 0.0
    numerator: str | None = None
    denominator: str | None = None


def load_rules(path: str | Path | None = None) -> dict[str, FieldRule]:
    """Load the rule table; the bundled tolerances.yaml is used when no path is given."""
    if path is None:
        text = resources.files("tapeaudit").joinpath("tolerances.yaml").read_text("utf-8")
    else:
        text = Path(path).read_text("utf-8")
    raw = yaml.safe_load(text)["fields"]
    rules: dict[str, FieldRule] = {}
    for name, spec in raw.items():
        kind = spec["rule"]
        if kind not in RULE_KINDS:
            raise ValueError(f"field {name}: unknown rule {kind!r}")
        rule = FieldRule(
            field=name,
            kind=kind,
            tolerance=float(spec.get("tolerance", 0.0)),
            numerator=spec.get("numerator"),
            denominator=spec.get("denominator"),
        )
        if kind == "recomputed" and not (rule.numerator and rule.denominator):
            raise ValueError(f"field {name}: recomputed rule needs numerator and denominator")
        rules[name] = rule
    return rules
