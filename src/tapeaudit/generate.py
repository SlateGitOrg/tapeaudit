"""Synthetic auto-loan pool, loan-file documents, defective tape and ground truth.

The documents hold the true values. The tape is derived from them with planted defects:

* APR digit transpositions in 0.8% of loans, four times as likely in dealer group DLR-17
* FICO from a different bureau pull (5-40 points off) in 1.5% of ORG-B loans
* single-character VIN typos in 0.3% of loans
* LTV computed from a stale vehicle value in 0.5% of loans
* current balances off by at most $0.50 in 20% of loans (inside tolerance, never exceptions)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from tapeaudit import vin as vin_check

POOL_SIZE = 12_000
CUTOFF = date(2025, 12, 31)
ORIGINATORS = ("ORG-A", "ORG-B", "ORG-C", "ORG-D")
ORIGINATOR_WEIGHTS = (0.35, 0.30, 0.20, 0.15)
CHANNELS = ("direct", "indirect-dealer")
DEALER_GROUPS = tuple(f"DLR-{i:02d}" for i in range(1, 21))
HOT_DEALER = "DLR-17"
HOT_DEALER_WEIGHT = 0.08
TERMS = (36, 48, 60, 72, 84)
TERM_WEIGHTS = (0.08, 0.12, 0.35, 0.33, 0.12)
STATES = ("TX", "CA", "FL", "GA", "OH", "PA", "IL", "NC", "MI", "AZ", "TN", "VA")
STATE_WEIGHTS = (0.17, 0.14, 0.12, 0.08, 0.08, 0.07, 0.07, 0.06, 0.06, 0.05, 0.05, 0.05)

APR_RATE = 0.008
FICO_RATE = 0.015
VIN_RATE = 0.003
LTV_RATE = 0.005
ROUNDING_RATE = 0.20

DOC_FIELDS = (
    "loan_id",
    "vin",
    "origination_date",
    "original_balance",
    "current_balance",
    "apr",
    "term",
    "fico",
    "state",
    "amount_financed",
    "vehicle_value",
    "ltv",
)
TAPE_COLUMNS = (
    "loan_id",
    "originator",
    "channel",
    "dealer_group",
    "vin",
    "origination_date",
    "original_balance",
    "current_balance",
    "apr",
    "term",
    "fico",
    "state",
    "amount_financed",
    "ltv",
)
_VIN_YEAR_CODES = "ABCDEFGHJKLMNPRSTVWXY123456789"
_VIN_SERIAL = "0123456789"


@dataclass
class Pool:
    tape: pd.DataFrame
    documents: list[dict]  # true values, same order as the tape
    truth: pd.DataFrame  # loan_id, field, defect
    rounding_loans: frozenset[str]  # loans with a within-tolerance balance difference


def _make_vin(rng: np.random.Generator) -> str:
    alphabet = np.array(list(vin_check.ALPHABET))
    chars = list(rng.choice(alphabet, size=17))
    chars[9] = str(rng.choice(list(_VIN_YEAR_CODES)))
    for i in range(11, 17):
        chars[i] = str(rng.choice(list(_VIN_SERIAL)))
    chars[8] = "0"
    chars[8] = vin_check.check_digit("".join(chars))
    return "".join(chars)


def _typo_vin(vin: str, rng: np.random.Generator) -> str:
    pos = int(rng.integers(0, 17))
    pool = "0123456789X" if pos == 8 else vin_check.ALPHABET
    options = [c for c in pool if c != vin[pos]]
    return vin[:pos] + str(rng.choice(options)) + vin[pos + 1 :]


def transpose_apr(apr: float) -> float | None:
    """Swap two adjacent decimal digits (0.0649 -> 0.0694) so the change exceeds 0.0006.

    Returns None when no swap changes the value enough (only when all four digits are equal).
    """
    digits = f"{apr:.4f}"[2:]
    for i in (2, 1, 0):
        swapped = digits[:i] + digits[i + 1] + digits[i] + digits[i + 2 :]
        value = int(swapped) / 10_000
        if abs(value - apr) >= 0.0006:
            return value
    return None


def _balance(principal: float, apr: float, term: int, elapsed: int) -> float:
    r = apr / 12
    k = min(elapsed, term - 1)
    growth = (1 + r) ** term
    return round(principal * (growth - (1 + r) ** k) / (growth - 1), 2)


def generate_pool(seed: int = 3, size: int = POOL_SIZE) -> Pool:
    """Build the pool; the same seed always gives the same pool, tape and ground truth."""
    rng = np.random.default_rng(seed)
    loan_ids = [f"LN{i:06d}" for i in range(1, size + 1)]
    originator = rng.choice(ORIGINATORS, size=size, p=ORIGINATOR_WEIGHTS)
    indirect = rng.random(size) < 0.7
    dealer_p = np.full(len(DEALER_GROUPS), (1 - HOT_DEALER_WEIGHT) / (len(DEALER_GROUPS) - 1))
    dealer_p[DEALER_GROUPS.index(HOT_DEALER)] = HOT_DEALER_WEIGHT
    dealer = np.where(indirect, rng.choice(DEALER_GROUPS, size=size, p=dealer_p), "")
    channel = np.where(indirect, CHANNELS[1], CHANNELS[0])
    days = rng.integers(0, (date(2025, 9, 30) - date(2021, 1, 1)).days + 1, size=size)
    term = rng.choice(TERMS, size=size, p=TERM_WEIGHTS)
    fico = np.clip(np.round(rng.normal(690, 60, size)), 450, 850).astype(int)
    state = rng.choice(STATES, size=size, p=STATE_WEIGHTS)
    apr = np.clip(0.04 + (720 - fico) * 0.0004 + rng.normal(0, 0.006, size), 0.0299, 0.2399)
    apr = np.round(apr, 4)
    value = np.round(np.exp(rng.normal(np.log(28_000), 0.35, size)), 2)
    target_ltv = np.clip(rng.normal(0.98, 0.12, size), 0.6, 1.3)
    financed = np.round(value * target_ltv, 2)
    original = np.round(financed + rng.integers(0, 60_000, size) / 100, 2)
    vins = [_make_vin(rng) for _ in range(size)]

    docs: list[dict] = []
    for i in range(size):
        origination = date(2021, 1, 1) + timedelta(days=int(days[i]))
        elapsed = (CUTOFF.year - origination.year) * 12 + CUTOFF.month - origination.month
        docs.append(
            {
                "loan_id": loan_ids[i],
                "vin": vins[i],
                "origination_date": origination.isoformat(),
                "original_balance": float(original[i]),
                "current_balance": _balance(
                    float(original[i]), float(apr[i]), int(term[i]), elapsed
                ),
                "apr": float(apr[i]),
                "term": int(term[i]),
                "fico": int(fico[i]),
                "state": str(state[i]),
                "amount_financed": float(financed[i]),
                "vehicle_value": float(value[i]),
                "ltv": round(float(financed[i] / value[i]), 4),
            }
        )

    tape = pd.DataFrame(
        {
            "loan_id": loan_ids,
            "originator": originator,
            "channel": channel,
            "dealer_group": dealer,
            **{c: [d[c] for d in docs] for c in TAPE_COLUMNS[4:]},
        }
    )[list(TAPE_COLUMNS)]
    truth: list[dict] = []

    # APR transpositions: exactly 0.8% of loans, DLR-17 loans four times as likely. A loan
    # whose APR has no usable transposition (all four digits equal, e.g. 0.1111) is skipped and
    # replaced by a fresh draw, so the count is exact for every seed and size.
    weight = np.where(dealer == HOT_DEALER, 4.0, 1.0)
    want = round(APR_RATE * size)
    chosen = [
        int(i) for i in sorted(rng.choice(size, want, replace=False, p=weight / weight.sum()))
    ]
    planted: list[tuple[int, float]] = []
    tried: set[int] = set()
    while True:
        for i in chosen:
            tried.add(i)
            changed = transpose_apr(float(apr[i]))
            if changed is not None:
                planted.append((i, changed))
        missing = want - len(planted)
        if missing <= 0:
            break
        rest = np.array([i for i in range(size) if i not in tried])
        w = weight[rest]
        chosen = [int(i) for i in rng.choice(rest, missing, replace=False, p=w / w.sum())]
    for i, changed in sorted(planted):
        tape.at[i, "apr"] = changed
        truth.append({"loan_id": loan_ids[i], "field": "apr", "defect": "digit_transposition"})

    # FICO from a different bureau pull, ORG-B only
    org_b = np.flatnonzero(originator == "ORG-B")
    for i in sorted(rng.choice(org_b, round(FICO_RATE * len(org_b)), replace=False)):
        shift = int(rng.integers(5, 41)) * int(rng.choice([-1, 1]))
        new = int(np.clip(fico[i] + shift, 300, 850))
        if new == fico[i]:
            new = int(fico[i]) - shift
        tape.at[i, "fico"] = new
        truth.append({"loan_id": loan_ids[i], "field": "fico", "defect": "other_bureau"})

    for i in sorted(rng.choice(size, round(VIN_RATE * size), replace=False)):
        tape.at[i, "vin"] = _typo_vin(vins[i], rng)
        truth.append({"loan_id": loan_ids[i], "field": "vin", "defect": "single_char_typo"})

    for i in sorted(rng.choice(size, round(LTV_RATE * size), replace=False)):
        stale = round(float(value[i]) * float(rng.uniform(0.75, 0.9)), 2)
        tape.at[i, "ltv"] = round(float(financed[i]) / stale, 4)
        truth.append({"loan_id": loan_ids[i], "field": "ltv", "defect": "stale_vehicle_value"})

    rounding: set[str] = set()
    for i in sorted(rng.choice(size, round(ROUNDING_RATE * size), replace=False)):
        cents = int(rng.integers(1, 51)) * int(rng.choice([-1, 1]))
        tape.at[i, "current_balance"] = round(docs[i]["current_balance"] + cents / 100, 2)
        rounding.add(loan_ids[i])

    truth_df = pd.DataFrame(truth, columns=["loan_id", "field", "defect"])
    truth_df = truth_df.sort_values(["loan_id", "field"], kind="stable").reset_index(drop=True)
    return Pool(tape=tape, documents=docs, truth=truth_df, rounding_loans=frozenset(rounding))


def write_tape(tape: pd.DataFrame, path: Path) -> None:
    tape.to_csv(path, index=False)


def write_loan_file(doc: dict, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{doc['loan_id']}.json"
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def write_pool(pool: Pool, out: Path) -> dict[str, Path]:
    """Write tape.csv, archive.jsonl (documents for every loan) and truth.csv."""
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "tape": out / "tape.csv",
        "archive": out / "archive.jsonl",
        "truth": out / "truth.csv",
    }
    write_tape(pool.tape, paths["tape"])
    with paths["archive"].open("w", encoding="utf-8") as fh:
        for doc in pool.documents:
            fh.write(json.dumps(doc, sort_keys=True) + "\n")
    pool.truth.to_csv(paths["truth"], index=False)
    return paths


def read_archive(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as fh:
        docs = [json.loads(line) for line in fh if line.strip()]
    return {d["loan_id"]: d for d in docs}
