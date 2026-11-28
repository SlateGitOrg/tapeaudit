"""Agreed-upon-procedures style Markdown report."""

from __future__ import annotations

from tapeaudit.audit import ANY, AuditResult
from tapeaudit.bounds import stratified_upper


def field_row(result: AuditResult, name: str) -> tuple[int, int, float, int]:
    """(loans sampled, loans with an exception, rate, pool upper bound) for one field."""
    sampled = sum(s.sampled for s in result.strata)
    exceptions = sum(s.exception_loans[name] for s in result.strata)
    bound = stratified_upper(
        [(s.pool, s.sampled, s.exception_loans[name]) for s in result.strata], result.alpha
    )
    return sampled, exceptions, exceptions / sampled, bound


def render_report(result: AuditResult) -> str:
    confidence = round((1 - result.alpha) * 100)
    k = len(result.strata)
    scheme = f"stratified by {result.stratify} ({k} strata)" if result.stratify else "simple random"
    lines = [
        "# Tape audit: agreed-upon procedures",
        "",
        f"Pool: {result.pool:,} loans. Sample: {result.sampled:,} loans, {scheme}, "
        f"seed {result.seed}.",
        "",
        "| Field | Loans sampled | Exceptions | Rate | "
        f"{confidence}% upper bound, exception loans in pool |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in [*result.fields, ANY]:
        sampled, exceptions, rate, bound = field_row(result, name)
        label = name if name != ANY else "**any field**"
        lines.append(f"| {label} | {sampled:,} | {exceptions} | {rate:.2%} | {bound:,} |")
    if result.stratify:
        lines += ["", "Allocation:", "", "| Stratum | Pool | Sampled |", "|---|---:|---:|"]
        lines += [f"| {s.stratum} | {s.pool:,} | {s.sampled:,} |" for s in result.strata]
    method = (
        f"each stratum gets an exact hypergeometric bound at alpha/{k} = {result.alpha / k:.4f} "
        "and the bounds are summed (Bonferroni: valid whatever the dependence between strata, "
        "but several times wider than a simple-random bound at the same n)"
        if k > 1
        else "an exact hypergeometric bound on a finite pool"
    )
    lines += [
        "",
        f"Upper bound: with {confidence}% confidence the pool holds no more exception loans "
        f"than shown; {method}. Exceptions count loans, not field differences.",
        "",
    ]
    return "\n".join(lines)
