"""Command line interface: generate, plan, run, report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tapeaudit.audit import AuditResult, read_tape, run_audit, write_outputs
from tapeaudit.bounds import min_sample_binomial, min_sample_hypergeom, target_count
from tapeaudit.compare import MalformedInputError
from tapeaudit.generate import (
    POOL_SIZE,
    generate_pool,
    read_archive,
    write_loan_file,
    write_pool,
)
from tapeaudit.report import render_report


def _cmd_generate(args: argparse.Namespace) -> int:
    pool = generate_pool(args.seed, args.size)
    paths = write_pool(pool, Path(args.out))
    print(f"wrote {len(pool.tape):,} loans, seed {args.seed}")
    for name, path in paths.items():
        print(f"  {name}: {path}")
    print(f"  planted defects: {len(pool.truth)}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    alpha = 1 - args.confidence
    allowed = args.allowed_exceptions
    limit = target_count(args.pool, args.target_rate)
    n_hyper = min_sample_hypergeom(args.pool, args.target_rate, alpha, allowed)
    n_binom = min_sample_binomial(args.target_rate, alpha, allowed)
    print(f"Pool: {args.pool:,} loans")
    print(
        f"Target: fewer than {limit:,} exception loans ({args.target_rate:.2%}) "
        f"at {args.confidence:.0%} confidence, up to {allowed} exceptions found"
    )
    print(f"n = {n_hyper} (hypergeometric, finite pool)")
    print(f"n = {n_binom} (binomial, Clopper-Pearson)")
    print(f"The finite-pool bound saves {n_binom - n_hyper} loans.")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    tape = read_tape(Path(args.tape))
    files = Path(args.files)
    archive = read_archive(Path(args.archive)) if args.archive else None

    def load(loan_id: str) -> dict:
        path = files / f"{loan_id}.json"
        if not path.exists():
            if archive is None or loan_id not in archive:
                raise SystemExit(f"error: no loan file for {loan_id} in {files}")
            write_loan_file(archive[loan_id], files)
        return json.loads(path.read_text(encoding="utf-8"))

    stratify = None if args.stratify == "none" else args.stratify
    result = run_audit(tape, load, args.n, stratify, args.seed, 1 - args.confidence)
    out = Path(args.out) if args.out else Path(args.tape).parent
    results_path, exceptions_path = write_outputs(result, out)
    print(f"sampled {result.sampled} of {result.pool:,} loans, {len(result.exceptions)} exceptions")
    print(f"results: {results_path}")
    print(f"exceptions: {exceptions_path}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.results).read_text(encoding="utf-8"))
    text = render_report(AuditResult.from_dict(raw))
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tapeaudit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="build a synthetic pool, tape and archive")
    gen.add_argument("--seed", type=int, default=3)
    gen.add_argument("--size", type=int, default=POOL_SIZE)
    gen.add_argument("--out", required=True)
    gen.set_defaults(func=_cmd_generate)

    plan = sub.add_parser("plan", help="minimum sample size under both models")
    plan.add_argument("--pool", type=int, required=True)
    plan.add_argument("--target-rate", type=float, required=True)
    plan.add_argument("--confidence", type=float, default=0.95)
    plan.add_argument("--allowed-exceptions", type=int, default=0)
    plan.set_defaults(func=_cmd_plan)

    run = sub.add_parser("run", help="sample, compare with loan files, tally exceptions")
    run.add_argument("--tape", required=True)
    run.add_argument("--files", required=True, help="directory of loan-file JSON documents")
    run.add_argument("--archive", help="archive.jsonl to pull missing loan files from")
    run.add_argument("--n", type=int, required=True)
    run.add_argument("--stratify", default="none", help="tape column, or none")
    run.add_argument("--seed", type=int, default=3)
    run.add_argument("--confidence", type=float, default=0.95)
    run.add_argument("--out", help="directory for results.json and exceptions.csv")
    run.set_defaults(func=_cmd_run)

    rep = sub.add_parser("report", help="render the Markdown report from results.json")
    rep.add_argument("--results", required=True)
    rep.add_argument("--out")
    rep.set_defaults(func=_cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except MalformedInputError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
