"""Paired bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np


def paired_bootstrap(a, b, n_boot: int = 10000, seed: int = 2026):
    """Paired bootstrap of mean(a - b) over examples; returns diff and percentile 95% CI."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    n = len(d)
    if n == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    return dict(diff=float(d.mean()), ci_low=float(np.percentile(means, 2.5)),
                ci_high=float(np.percentile(means, 97.5)), n=int(n))
