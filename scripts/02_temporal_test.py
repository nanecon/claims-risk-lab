"""Train on Panels 21, 22, 23 and 26, test on Panel 27. Dollars are 2023 dollars."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from claims_risk.evaluate import bootstrap_ratio, log_loss_each
from claims_risk.features import make_features
from claims_risk.models import (
    AgeSpendingGroups,
    EmpiricalTailModel,
    PriorSpendingGroups,
    TailModel,
    TwoPartLognormal,
)
from claims_risk.pool import load_pool

ROOT = Path(__file__).resolve().parents[1]
TEST_PANEL = 27
MAIN = "Tail model (GPD)"
MODELS = {
    "Prior-spending groups": PriorSpendingGroups,
    "Age x spending groups": AgeSpendingGroups,
    "Two-part lognormal": TwoPartLognormal,
    MAIN: TailModel,
    "Tail model, empirical": EmpiricalTailModel,
}

pool = load_pool(ROOT / "data" / "raw")
insured = (pool["AGEY1X"] < 65) & (pool["PRVEVY1"] == 1)
# name: (people, outcome, levels, training panels)
ANALYSES = {
    "Everyone, all spending": (pool, "TOTEXPY2", [25_000, 50_000, 100_000, 250_000], [21, 22, 23, 26]),
    "Same, without Panel 26": (pool, "TOTEXPY2", [25_000, 50_000, 100_000], [21, 22, 23]),
    "Under 65, private insurance payments": (pool[insured], "TOTPRVY2", [25_000, 50_000, 100_000], [21, 22, 23, 26]),
}

all_rows, all_groups = [], []
for title, (df, target, levels, train_panels) in ANALYSES.items():
    train, test = df[df["PANEL"].isin(train_panels)], df[df["PANEL"] == TEST_PANEL]
    y, house = test[target].to_numpy(float), test["HOUSE"].to_numpy()
    X_train, X_test = make_features(train), make_features(test)
    fitted = {m: c().fit(X_train, train[target].to_numpy(float)) for m, c in MODELS.items()}
    print(f"\n=== {title}: train {len(train):,}, test {len(test):,}")
    print("mean of target: train", round(train[target].mean()), " test", round(y.mean()),
          f"  tail threshold ${fitted[MAIN].u_:,.0f}, GPD shape {fitted[MAIN].shape_:.2f}")
    for a in levels:
        event = y > a
        main_loss = log_loss_each(event, fitted[MAIN].prob_above(X_test, a))
        n_train = int((train[target] > a).sum())
        for m, model in fitted.items():
            p, e = model.prob_above(X_test, a), model.expected_excess(X_test, a)
            ratio, r_lo, r_hi = bootstrap_ratio(e, np.maximum(y - a, 0), house)
            gain, g_lo, g_hi = bootstrap_ratio(log_loss_each(event, p) - main_loss, np.ones(len(y)), house)
            all_rows.append({
                "analysis": title, "level": a, "n_train": n_train, "n_test": int(event.sum()),
                "model": m, "pred/actual": ratio, "ratio_low": r_lo, "ratio_high": r_hi,
                "AUC": roc_auc_score(event, p), "loss": log_loss_each(event, p).mean(),
                "loss minus main": gain, "gain_low": g_lo, "gain_high": g_hi,
            })
    n_cond = X_test[["diabetes", "hypertension", "heart_disease", "stroke", "emphysema", "arthritis"]].sum(axis=1)
    masks = {"Under 40": test["AGEY1X"] < 40, "40 to 64": test["AGEY1X"].between(40, 64),
             "65 and over": test["AGEY1X"] >= 65, "No condition": n_cond == 0,
             "1-2 conditions": n_cond.between(1, 2), "3+ conditions": n_cond >= 3}
    a = levels[0]
    for g, mask in masks.items():
        mask = mask.to_numpy()
        if mask.sum() == 0:
            continue
        for m, model in fitted.items():
            r, lo, hi = bootstrap_ratio(model.expected_excess(X_test, a)[mask],
                                        np.maximum(y - a, 0)[mask], house[mask])
            all_groups.append({"analysis": title, "group": g, "n": mask.sum(), "model": m,
                               "pred/actual": r, "low": lo, "high": hi})

rows, groups = pd.DataFrame(all_rows), pd.DataFrame(all_groups)
for title in ANALYSES:
    print(f"\n### {title}")
    print(rows[rows["analysis"] == title].drop(columns="analysis").round(4).to_string(index=False))
    g = groups[groups["analysis"] == title]
    print(g.pivot(index="group", columns="model", values="pred/actual").round(2).to_string())
    print(g[g["model"].isin([MAIN, "Age x spending groups"])].drop(columns="analysis").round(2).to_string(index=False))
rows.to_csv(ROOT / "reports" / "02_temporal_test.csv", index=False)
groups.to_csv(ROOT / "reports" / "02_by_group.csv", index=False)
