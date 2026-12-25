"""Log loss and household bootstrap."""

import numpy as np

EPS = 1e-5


def log_loss_each(event, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -np.where(event, np.log(p), np.log(1 - p))


def bootstrap_ratio(top, bottom, house, draws=2000, seed=0):
    """sum(top) / sum(bottom) with a 95% interval, resampling households."""
    _, h = np.unique(house, return_inverse=True)
    t, b = np.bincount(h, weights=top), np.bincount(h, weights=bottom)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        i = rng.integers(0, len(t), len(t))
        out.append(t[i].sum() / b[i].sum())
    low, high = np.percentile(out, [2.5, 97.5])
    return t.sum() / b.sum(), low, high
