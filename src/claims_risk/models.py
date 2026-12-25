"""Baselines and the basic tail model.

Each model has prob_above(X, a) = P(Y > a | X) and expected_excess(X, a) = E[(Y - a)+ | X].
"""

import numpy as np
from scipy.stats import genpareto, norm
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))


class PriorSpendingGroups:
    """Empirical distribution within bins of last year's spending.

    Probabilities are shrunk 5% toward the overall rate so that empty cells are not 0.
    """

    smooth = 0.05

    def fit(self, X, y):
        self.all_ = y
        s = X["log_total"].to_numpy()
        self.cuts_ = np.quantile(s[s > 0], [0.25, 0.5, 0.75, 0.9, 0.97])
        g = self._group(X)
        self.y_ = {k: y[g == k] for k in np.unique(g)}
        return self

    def _group(self, X):
        s = X["log_total"].to_numpy()
        return np.where(s > 0, 1 + np.searchsorted(self.cuts_, s), 0)

    def _apply(self, X, func):
        table = {k: func(v) for k, v in self.y_.items()}
        return np.array([table[k] for k in self._group(X)])

    def prob_above(self, X, a):
        p = self._apply(X, lambda v: np.mean(v > a))
        return (1 - self.smooth) * p + self.smooth * np.mean(self.all_ > a)

    def expected_excess(self, X, a):
        return self._apply(X, lambda v: np.mean(np.maximum(v - a, 0)))


class AgeSpendingGroups(PriorSpendingGroups):
    """Same, with 3 age bands x 4 spending bins."""

    def fit(self, X, y):
        self.all_ = y
        s = X["log_total"].to_numpy()
        self.cuts_ = np.quantile(s[s > 0], [0.5, 0.85])
        g = self._group(X)
        self.y_ = {k: y[g == k] for k in np.unique(g)}
        return self

    def _group(self, X):
        band = np.searchsorted([4.0, 6.5], X["age"], side="right")  # ages 40 and 65
        return 10 * band + super()._group(X)


class TwoPartLognormal:
    """Logit for any spending, then a normal model for log spending."""

    def fit(self, X, y):
        pos = y > 0
        self.any_ = _logit().fit(X, pos)
        logy = np.log(y[pos])
        self.reg_ = LinearRegression().fit(X[pos], logy)
        self.sd_ = np.std(logy - self.reg_.predict(X[pos]))
        return self

    def prob_above(self, X, a):
        z = (np.log(a) - self.reg_.predict(X)) / self.sd_
        return self.any_.predict_proba(X)[:, 1] * norm.sf(z)

    def expected_excess(self, X, a):
        m, s = self.reg_.predict(X), self.sd_
        z = (np.log(a) - m) / s
        excess = np.exp(m + s**2 / 2) * norm.cdf(s - z) - a * norm.sf(z)
        return self.any_.predict_proba(X)[:, 1] * excess


class TailModel:
    """Logit for Y > u, then a generalized Pareto distribution (GPD) for Y - u.

    u is the 90th percentile of the training data. Only defined for a >= u.
    """

    def __init__(self, quantile=0.90):
        self.quantile = quantile

    def fit(self, X, y):
        self.u_ = np.quantile(y, self.quantile)
        big = y > self.u_
        self.big_ = _logit().fit(X, big)
        self.shape_, _, self.scale_ = genpareto.fit(y[big] - self.u_, floc=0)
        if self.shape_ >= 1:
            raise ValueError("Tail too heavy: the expected excess is infinite.")
        return self

    def _check(self, a):
        if a < self.u_:
            raise ValueError(f"a={a} is below the tail threshold {self.u_:.0f}")

    def prob_above(self, X, a):
        self._check(a)
        p_big = self.big_.predict_proba(X)[:, 1]
        return p_big * genpareto.sf(a - self.u_, self.shape_, scale=self.scale_)

    def expected_excess(self, X, a):
        # mean excess of a GPD
        extra = (self.scale_ + self.shape_ * (a - self.u_)) / (1 - self.shape_)
        return self.prob_above(X, a) * extra


class EmpiricalTailModel(TailModel):
    """TailModel with the empirical excess distribution instead of the GPD."""

    def fit(self, X, y):
        self.u_ = np.quantile(y, self.quantile)
        self.big_ = _logit().fit(X, y > self.u_)
        self.tail_ = y[y > self.u_]
        return self

    def prob_above(self, X, a):
        self._check(a)
        return self.big_.predict_proba(X)[:, 1] * np.mean(self.tail_ > a)

    def expected_excess(self, X, a):
        self._check(a)
        return self.big_.predict_proba(X)[:, 1] * np.mean(np.maximum(self.tail_ - a, 0))
