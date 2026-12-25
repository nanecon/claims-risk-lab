"""Model features, all from year 1 of the panel."""

import numpy as np
import pandas as pd

# 1 = yes, 2 = no, negative = missing
CONDITIONS = {
    "diabetes": "DIABDXY1_M18",
    "hypertension": "HIBPDXY1",
    "heart_disease": "CHDDXY1",
    "stroke": "STRKDXY1",
    "emphysema": "EMPHDXY1",
    "arthritis": "ARTHDXY1",
}


def make_features(df, use_conditions=True):
    """Feature matrix. Race is left out on purpose."""
    X = pd.DataFrame(index=df.index)
    X["age"] = df["AGEY1X"] / 10             # in decades
    X["age_sq"] = X["age"] ** 2 / 10
    X["female"] = (df["SEX"] == 2).astype(float)

    X["log_total"] = np.log1p(df["TOTEXPY1"].clip(lower=0))
    X["any_spending"] = (df["TOTEXPY1"] > 0).astype(float)
    X["log_drugs"] = np.log1p(df["RXEXPY1"].clip(lower=0))
    X["log_office_visits"] = np.log1p(df["OBTOTVY1"].clip(lower=0))
    X["any_er"] = (df["ERTOTY1"] > 0).astype(float)
    X["any_inpatient"] = (df["IPDISY1"] > 0).astype(float)

    # round 2, 4 = fair, 5 = poor
    X["poor_health"] = (df["RTHLTH2"] >= 4).astype(float)
    X["private_ins"] = (df["PRVEVY1"] == 1).astype(float)
    X["uninsured"] = (df["INSCOVY1"] == 3).astype(float)

    if use_conditions:
        for name, col in CONDITIONS.items():
            X[name] = (df[col] == 1).astype(float)
    return X


def household_id(df):
    """DUPERSID without the 3-digit person number."""
    return df["DUPERSID"].astype(str).str[:-3]
