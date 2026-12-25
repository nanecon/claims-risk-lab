"""Simulated people for tests and CI."""

import numpy as np
import pandas as pd
from scipy.stats import genpareto


def fake_people(n=20_000, seed=0):
    """Simulated data with MEPS variable names and codes."""
    rng = np.random.default_rng(seed)
    total = np.where(rng.random(n) < 0.15, 0, np.exp(rng.normal(7, 1.6, n)))
    df = pd.DataFrame({
        "AGEY1X": rng.integers(0, 65, n), "SEX": rng.integers(1, 3, n),
        "TOTEXPY1": total, "RXEXPY1": total * rng.uniform(0, 0.5, n),
        "OBTOTVY1": rng.poisson(4, n), "ERTOTY1": rng.poisson(0.2, n), "IPDISY1": rng.poisson(0.05, n),
        "RTHLTH2": rng.integers(1, 6, n), "PRVEVY1": 1, "INSCOVY1": 1,
    })
    for col in ["DIABDXY1_M18", "HIBPDXY1", "CHDDXY1", "STRKDXY1", "EMPHDXY1", "ARTHDXY1"]:
        df[col] = np.where(rng.random(n) < 0.1, 1, 2)
    # keep more than 10% in the tail so the 90th percentile falls inside it
    chance = 1 / (1 + np.exp(3.5 - 0.3 * np.log1p(total)))
    big = rng.random(n) < chance
    df["TOTPRVY2"] = rng.uniform(0, 8_000, n)
    df.loc[big, "TOTPRVY2"] = 8_000 + genpareto.rvs(0.3, scale=15_000, size=big.sum(), random_state=seed)
    return df
