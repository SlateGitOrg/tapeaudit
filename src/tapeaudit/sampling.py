"""Seeded simple random and stratified samples of loan ids."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

POOL_LABEL = "all"


@dataclass(frozen=True)
class Sample:
    ids: tuple[str, ...]  # sorted
    pool_sizes: dict[str, int]
    allocation: dict[str, int]
    stratum_of: dict[str, str]  # sampled id -> stratum


def allocate(sizes: Mapping[str, int], n: int) -> dict[str, int]:
    """Proportional allocation, largest-remainder rounding, at least one loan per stratum."""
    total = sum(sizes.values())
    labels = sorted(sizes)
    if not labels:
        raise ValueError("no strata")
    if not len(labels) <= n <= total:
        raise ValueError(f"n must be between the number of strata ({len(labels)}) and {total}")
    quota = {s: n * sizes[s] / total for s in labels}
    alloc = {s: min(sizes[s], max(1, int(quota[s]))) for s in labels}
    remainder = {s: quota[s] - int(quota[s]) for s in labels}
    while sum(alloc.values()) < n:  # highest remainder first, label breaks ties
        room = [s for s in labels if alloc[s] < sizes[s]]
        pick = max(room, key=lambda s: (remainder[s], -labels.index(s)))
        alloc[pick] += 1
        remainder[pick] = -1.0
    while sum(alloc.values()) > n:  # lowest remainder first among strata above one loan
        extra = [s for s in labels if alloc[s] > 1]
        pick = min(extra, key=lambda s: (remainder[s], labels.index(s)))
        alloc[pick] -= 1
        remainder[pick] = 2.0
    return alloc


def stratified_sample(
    ids: Sequence[str], strata: Sequence[str] | None, n: int, seed: int
) -> Sample:
    """Draw n ids; strata=None means a single stratum, i.e. a simple random sample."""
    if len(set(ids)) != len(ids):
        raise ValueError("loan ids must be unique")
    labels = [POOL_LABEL] * len(ids) if strata is None else list(strata)
    if len(labels) != len(ids):
        raise ValueError("ids and strata differ in length")
    members: dict[str, list[str]] = {}
    for loan_id, label in zip(ids, labels, strict=True):
        members.setdefault(label, []).append(loan_id)
    sizes = {s: len(v) for s, v in members.items()}
    alloc = allocate(sizes, n)
    rng = np.random.default_rng(seed)
    chosen: dict[str, str] = {}
    for label in sorted(members):
        pool = sorted(members[label])
        picks = rng.choice(len(pool), size=alloc[label], replace=False)
        for i in picks:
            chosen[pool[int(i)]] = label
    return Sample(ids=tuple(sorted(chosen)), pool_sizes=sizes, allocation=alloc, stratum_of=chosen)


def simple_sample(ids: Sequence[str], n: int, seed: int) -> Sample:
    return stratified_sample(ids, None, n, seed)
