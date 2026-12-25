"""Tail models with splines or boosting and a person-specific GPD scale.

The scale regression is a small parametric version of Velthoen et al. (2023), "Gradient
boosting for extreme quantile regression".
"""

import numpy as np
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from scipy.stats import genpareto
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from claims_risk.models import TailModel, _logit

SPLINE_COLUMNS = ["log_total", "log_drugs", "log_office_visits", "age"]
TAIL_COLUMNS = ["log_total", "age", "any_inpatient"]


def spline_logit():
    """Logistic regression with splines in SPLINE_COLUMNS."""
    bend = SplineTransformer(n_knots=6, degree=3, knots="quantile", extrapolation="linear")
    return make_pipeline(
        ColumnTransformer([("bend", bend, SPLINE_COLUMNS)], remainder="passthrough"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=5000),
    )


def boosting():
    return LGBMClassifier(
        n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10,
        random_state=0, n_jobs=4, verbose=-1,
    )


class FlexibleTail(TailModel):
    """TailModel with any classifier; personal=True lets the GPD scale vary."""

    def __init__(self, classifier=_logit, personal=False, quantile=0.90):
        super().__init__(quantile)
        self.classifier = classifier
        self.personal = personal

    def fit(self, X, y):
        self.u_ = np.quantile(y, self.quantile)
        big = y > self.u_
        self.big_ = self.classifier().fit(X, big)
        excess = y[big] - self.u_
        self.shape_, _, self.scale_ = genpareto.fit(excess, floc=0)
        if self.personal:
            self._fit_personal(X[big], excess)
        if self.shape_ >= 1:
            raise ValueError("Tail too heavy: the expected excess is infinite.")
        return self

    def _fit_personal(self, X, excess):
        """MLE with log(scale) linear in TAIL_COLUMNS and a common shape."""
        Z = X[TAIL_COLUMNS].to_numpy(float)
        self.center_, self.spread_ = Z.mean(axis=0), Z.std(axis=0) + 1e-9
        Z = np.column_stack([np.ones(len(Z)), (Z - self.center_) / self.spread_])

        def negative_log_likelihood(params):
            shape, scale = params[0], np.exp(Z @ params[1:])
            value = -genpareto.logpdf(excess, shape, scale=scale).sum()
            return value if np.isfinite(value) else 1e12

        start = np.r_[self.shape_, np.log(self.scale_), np.zeros(Z.shape[1] - 1)]
        result = minimize(negative_log_likelihood, start, method="Nelder-Mead",
                          options={"maxiter": 5000, "maxfev": 5000, "xatol": 1e-4, "fatol": 1e-3})
        self.shape_, self.beta_ = result.x[0], result.x[1:]

    def _scale(self, X):
        if not self.personal:
            return np.full(len(X), self.scale_)
        Z = (X[TAIL_COLUMNS].to_numpy(float) - self.center_) / self.spread_
        return np.exp(np.column_stack([np.ones(len(Z)), Z]) @ self.beta_)

    def prob_above(self, X, a):
        self._check(a)
        p_big = self.big_.predict_proba(X)[:, 1]
        return p_big * genpareto.sf(a - self.u_, self.shape_, scale=self._scale(X))

    def expected_excess(self, X, a):
        extra = (self._scale(X) + self.shape_ * (a - self.u_)) / (1 - self.shape_)
        return self.prob_above(X, a) * extra


class Average:
    """Equal-weight average of several models."""

    def __init__(self, *models):
        self.models = models

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def prob_above(self, X, a):
        return np.mean([m.prob_above(X, a) for m in self.models], axis=0)

    def expected_excess(self, X, a):
        return np.mean([m.expected_excess(X, a) for m in self.models], axis=0)
