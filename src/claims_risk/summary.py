"""Weighted summaries of the spending distribution (y = spending, w = survey weight)."""

import numpy as np


def share_zero(y, w):
    """Weighted share with zero spending."""
    y, w = np.asarray(y, float), np.asarray(w, float)
    return w[y == 0].sum() / w.sum()


def weighted_mean(y, w):
    return np.average(np.asarray(y, float), weights=np.asarray(w, float))


def weighted_quantile(y, w, q):
    """Weighted quantile."""
    y, w = np.asarray(y, float), np.asarray(w, float)
    order = np.argsort(y)
    cum = np.cumsum(w[order]) / w.sum()
    i = np.searchsorted(cum, q)
    return y[order][min(i, len(y) - 1)]


def top_share(y, w, top):
    """Share of spending by the top fraction of spenders."""
    y, w = np.asarray(y, float), np.asarray(w, float)
    order = np.argsort(-y)
    y, w = y[order], w[order]
    before = (np.cumsum(w) - w) / w.sum()
    # the person at the cutoff counts partially
    inside = np.clip((top - before) / (w / w.sum()), 0, 1)
    return (y * w * inside).sum() / (y * w).sum()
