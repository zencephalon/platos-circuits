"""Statistical helpers: paired bootstrap CIs, exact McNemar test, and sign-flip permutation."""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np


def bootstrap_ci(
    hits: Sequence[float | int | bool],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Return mean and 95% bootstrap confidence interval."""
    arr = np.asarray(hits, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(arr.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "n": int(arr.size),
    }


def exact_mcnemar_p(
    hits_a: Sequence[int | bool],
    hits_b: Sequence[int | bool],
) -> Tuple[float, int, int]:
    """Exact two-sided McNemar test on paired binary outcomes.

    Returns:
        (p_value, n_a_only, n_b_only)
    """
    a = np.asarray(hits_a, dtype=bool)
    b = np.asarray(hits_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Mismatched shapes: {a.shape} vs {b.shape}")
    n10 = int(np.sum(a & (~b)))
    n01 = int(np.sum((~a) & b))
    n = n10 + n01
    if n == 0:
        return 1.0, n10, n01
    k = min(n10, n01)
    # Exact binomial tail: 2 * sum_{i=0..k} C(n, i) * 2^{-n}
    log_denom = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom
        tail += math.exp(log_term)
    return min(1.0, 2.0 * tail), n10, n01


def permutation_test_paired(
    diffs: Sequence[float],
    n_flips: int = 20000,
    seed: int = 42,
) -> float:
    """One-sided sign-flip permutation test that mean(diffs) > 0."""
    d = np.asarray(diffs, dtype=np.float64)
    if d.size == 0:
        return 1.0
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_flips, d.size))
    perm_means = (signs * d[None, :]).mean(axis=1)
    return float((np.sum(perm_means >= obs) + 1) / (n_flips + 1))
