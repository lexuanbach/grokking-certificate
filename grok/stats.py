"""Small, dependency-light statistics helpers (bootstrap CIs + paired bootstrap)."""
import numpy as np


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    boots = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    return float(v.mean()), float(np.percentile(boots, 100 * alpha / 2)), float(np.percentile(boots, 100 * (1 - alpha / 2)))


def paired_bootstrap_diff(a, b, n_boot=2000, alpha=0.05, seed=0):
    """Paired bootstrap on mean(a) - mean(b) over matched units (+ two-sided p-value)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(a[idx].mean() - b[idx].mean())
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(a.mean() - b.mean()), float(lo), float(hi), float(min(p, 1.0))
