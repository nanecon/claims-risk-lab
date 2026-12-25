import numpy as np
import pandas as pd
import pytest
from scipy.stats import genpareto

from claims_risk.flexible import FlexibleTail
from claims_risk.models import TailModel


@pytest.fixture
def fake():
    """People with higher spending last year have a larger typical excess."""
    rng = np.random.default_rng(0)
    n = 60_000
    X = pd.DataFrame({
        "log_total": rng.normal(8, 1, n),
        "age": rng.uniform(0, 8, n),
        "any_inpatient": rng.integers(0, 2, n).astype(float),
    })
    y = rng.uniform(0, 20_000, n)
    big = rng.random(n) < 0.10
    scale = 20_000 * np.exp(0.5 * (X["log_total"].to_numpy() - 8))
    y[big] = 20_000 + genpareto.rvs(0.2, scale=scale[big], random_state=1)
    return X, y


def test_without_options_it_equals_tail_model(fake):
    X, y = fake
    a = FlexibleTail().fit(X, y).prob_above(X, 50_000)
    b = TailModel().fit(X, y).prob_above(X, 50_000)
    assert a == pytest.approx(b)


def test_personal_tail_recovers_the_true_slope(fake):
    X, y = fake
    m = FlexibleTail(personal=True).fit(X, y)
    slope = m.beta_[1] / m.spread_[0]  # back to the original units of log_total
    assert slope == pytest.approx(0.5, abs=0.07)
    assert m.shape_ == pytest.approx(0.2, abs=0.05)
