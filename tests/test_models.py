import numpy as np
import pandas as pd
import pytest
from scipy.stats import genpareto

from claims_risk.models import (
    AgeSpendingGroups,
    PriorSpendingGroups,
    TailModel,
    TwoPartLognormal,
)


@pytest.fixture
def fake():
    """Fake data: 10% of people have very high spending with a known GPD tail."""
    rng = np.random.default_rng(0)
    n = 40_000
    X = pd.DataFrame({"log_total": rng.normal(5, 1, n)})
    big = rng.random(n) < 0.10
    y = rng.uniform(1, 20_000, n)
    y[big] = 20_000 + genpareto.rvs(0.3, scale=20_000, size=big.sum(), random_state=1)
    return X, y


def test_tail_model_recovers_known_tail(fake):
    X, y = fake
    m = TailModel().fit(X, y)
    assert m.shape_ == pytest.approx(0.3, abs=0.06)
    true = 0.10 * genpareto.sf(80_000, 0.3, scale=20_000) * (20_000 + 0.3 * 80_000) / 0.7
    assert m.expected_excess(X, 100_000).mean() == pytest.approx(true, rel=0.12)


def test_tail_model_refuses_values_below_threshold(fake):
    X, y = fake
    with pytest.raises(ValueError):
        TailModel().fit(X, y).prob_above(X, 100)


def test_groups_baseline_matches_training_average(fake):
    X, y = fake
    m = PriorSpendingGroups().fit(X, y)
    actual = np.maximum(y - 50_000, 0).mean()
    assert m.expected_excess(X, 50_000).mean() == pytest.approx(actual)


def test_lognormal_formula_matches_simulation():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"log_total": rng.normal(0, 1, 200_000)})
    y = np.exp(7 + 0.5 * X["log_total"].to_numpy() + rng.normal(0, 1, len(X)))
    y[:1000] = 0
    m = TwoPartLognormal().fit(X, y)
    actual = np.maximum(y - 5_000, 0).mean()
    assert m.expected_excess(X, 5_000).mean() == pytest.approx(actual, rel=0.03)


def test_age_groups_separate_young_and_old():
    # Same spending last year, but older people spend more in the second year
    X = pd.DataFrame({"age": [3.0] * 50 + [7.0] * 50, "log_total": [5.0] * 100})
    y = np.array([0.0] * 50 + [60_000.0] * 50)
    p = AgeSpendingGroups().fit(X, y).prob_above(X, 50_000)
    # True rates are 0 and 1; mixing in 5% of the overall 0.5 gives 0.025 and 0.975
    assert p[:50] == pytest.approx(0.025)
    assert p[50:] == pytest.approx(0.975)
