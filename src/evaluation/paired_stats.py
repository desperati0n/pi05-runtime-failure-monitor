"""Paired statistical testing and deterministic state-verification utilities."""
from __future__ import annotations

import hashlib
import math
from typing import Sequence

import numpy as np


def mcnemar_exact_p(rescue: int, harm: int) -> float:
    """Exact two-sided binomial McNemar p-value given discordant counts (R, H)."""
    n = int(rescue) + int(harm)
    if n == 0:
        return 1.0
    k = min(int(rescue), int(harm))
    return float(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)))


def paired_bootstrap_ci(
    base_succ: Sequence[bool],
    method_succ: Sequence[bool],
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% percentile bootstrap confidence interval for paired success-rate difference."""
    if len(base_succ) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    diffs = np.asarray(method_succ, dtype=np.float64) - np.asarray(base_succ, dtype=np.float64)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    lo, hi = np.percentile(diffs[idx].mean(axis=1), [2.5, 97.5])
    return (float(lo), float(hi))


def clopper_pearson_upper_onesided(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound for Binomial(n, p)."""
    if n <= 0 or k >= n:
        return 1.0
    if k == 0:
        return float(1.0 - (alpha ** (1.0 / n)))
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = sum(math.comb(n, j) * (mid**j) * ((1.0 - mid) ** (n - j)) for j in range(k + 1))
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return float(hi)


def auroc_exact(y_true: Sequence[bool] | np.ndarray, y_score: Sequence[float] | np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC supporting ties."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    if len(y) == 0 or y.all() or (~y).all():
        return float("nan")
    pos = s[y]
    neg = s[~y]
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def obs0_hash(img: np.ndarray, obs: np.ndarray) -> str:
    """Short deterministic SHA-256 fingerprint of initial RGB frame + proprioceptive observation.

    Used to assert bit-exact paired initial states across baseline and adapted policies.
    """
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(img).tobytes())
    h.update(np.ascontiguousarray(obs, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]
