"""End-to-end demo on the seed-3 pool: plan, stratified audit, report, two-stage plan, coverage."""

from __future__ import annotations

import numpy as np

from tapeaudit.audit import run_audit
from tapeaudit.bounds import (
    clopper_pearson_upper,
    hypergeom_upper,
    min_sample_binomial,
    min_sample_hypergeom,
    stratified_upper,
)
from tapeaudit.generate import generate_pool
from tapeaudit.plans import search_plan
from tapeaudit.report import render_report
from tapeaudit.simulate import exact_coverage, simulate_coverage, simulate_stratified_coverage


def main() -> None:
    pool = generate_pool(seed=3)
    n_pool = len(pool.tape)
    print(f"Pool: {n_pool:,} synthetic loans, {len(pool.truth)} planted defects")
    print(
        f"Plan: n = {min_sample_hypergeom(n_pool, 0.01)} (hypergeometric), "
        f"n = {min_sample_binomial(0.01)} (binomial)"
    )
    print(
        f"Bound after 0 exceptions in 295: {hypergeom_upper(0, 295, n_pool)} loans "
        f"(Clopper-Pearson x pool: {clopper_pearson_upper(0, 295) * n_pool:.1f})"
    )
    print()

    docs = {d["loan_id"]: d for d in pool.documents}
    tape = pool.tape.astype(str)
    result = run_audit(tape, docs.__getitem__, n=295, stratify="originator", seed=3)
    print(render_report(result))
    zero = stratified_upper([(s.pool, s.sampled, 0) for s in result.strata])
    print(
        f"Same sample, 0 exceptions: stratified Bonferroni bound {zero} loans "
        f"({zero / hypergeom_upper(0, 295, n_pool):.1f}x the simple-random 119)"
    )
    print()

    truth_apr = set(pool.truth.loc[pool.truth["field"] == "apr", "loan_id"])
    print(
        "Two-stage plan, cheapest on the search grid "
        "(pool 12,000; accept 0.25% exceptions, reject 1.5%):"
    )
    plan = search_plan(n_pool, good_count=30, bad_count=180)
    print(
        f"  n1={plan.n1} c1={plan.c1} n2={plan.n2} c2={plan.c2}; "
        f"P(accept | 30) = {plan.accept_probability(30):.4f}, "
        f"P(accept | 180) = {plan.accept_probability(180):.4f}, "
        f"mean loans examined at 30 = {plan.expected_sample_size(30):.1f}"
    )
    print()

    flags = tape["loan_id"].isin(truth_apr).to_numpy()
    cov = simulate_coverage(np.asarray(flags), n=295, runs=2000, seed=11)
    print(
        f"Coverage over {cov.runs:,} seeded audits of n = {cov.sample_size} "
        f"({cov.true_exceptions} true APR-exception loans):"
    )
    print(
        f"  hypergeometric 95% bound covers {cov.hypergeom_coverage:.1%}, "
        f"mean bound {cov.hypergeom_mean_bound:.1f}"
    )
    print(
        f"  Clopper-Pearson x pool covers {cov.binomial_coverage:.1%}, "
        f"mean bound {cov.binomial_mean_bound:.1f}"
    )

    strat = simulate_stratified_coverage(
        flags, tape["originator"].to_numpy(), n=295, runs=2000, seed=11
    )
    print(
        f"  stratified Bonferroni bound covers {strat.coverage:.1%}, "
        f"mean bound {strat.mean_bound:.1f}"
    )
    print(
        "Exact coverage of the hypergeometric bound at n = 295: "
        f"{exact_coverage(n_pool, 100, 295):.2%} at 100 true loans, "
        f"{exact_coverage(n_pool, 120, 295):.2%} at 120 (the bound is tight there)"
    )


if __name__ == "__main__":
    main()
