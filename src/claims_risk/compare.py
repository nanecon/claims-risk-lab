"""Out-of-panel comparison of the selected model with the baselines."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from claims_risk.evaluate import bootstrap_ratio, log_loss_each
from claims_risk.features import CONDITIONS, make_features
from claims_risk.flexible import Average, FlexibleTail, boosting, spline_logit
from claims_risk.models import AgeSpendingGroups, PriorSpendingGroups, TailModel

LEVELS = [25_000, 50_000, 100_000]
TRAIN = [21, 22, 23, 26]
CHOSEN = "Chosen model"
MODELS = {
    "Prior-spending groups": PriorSpendingGroups,
    "Age x spending groups": AgeSpendingGroups,
    "Tail model (first version)": TailModel,
    CHOSEN: lambda: Average(FlexibleTail(spline_logit, personal=True),
                            FlexibleTail(boosting, personal=True)),
}


def predict_out_of_panel(pool, target, levels=LEVELS):
    """Predict each panel from the training panels other than itself."""
    X, y, panel = make_features(pool), pool[target].to_numpy(float), pool["PANEL"].to_numpy()
    prob = {(m, a): np.full(len(y), np.nan) for m in MODELS for a in levels}
    excess = {(m, a): np.full(len(y), np.nan) for m in MODELS for a in levels}
    for held_out in [27] + TRAIN:
        train = np.isin(panel, [p for p in TRAIN if p != held_out])
        test = panel == held_out
        for name, make in MODELS.items():
            model = make().fit(X[train], y[train])
            for a in levels:
                prob[name, a][test] = model.prob_above(X[test], a)
                excess[name, a][test] = model.expected_excess(X[test], a)
    return prob, excess


def compare(pool, target):
    """Accuracy and subgroup tables for (A) Panel 27 and (B) the held-out training panels."""
    X, y = make_features(pool), pool[target].to_numpy(float)
    panel, house = pool["PANEL"].to_numpy(), pool["HOUSE"].to_numpy()
    prob, excess = predict_out_of_panel(pool, target)

    rows, groups = [], []
    n_cond = X[list(CONDITIONS)].sum(axis=1).to_numpy()
    age = pool["AGEY1X"].to_numpy()
    masks = {"Under 40": age < 40, "40 to 64": (age >= 40) & (age < 65), "65 and over": age >= 65,
             "No condition": n_cond == 0, "1-2 conditions": (n_cond >= 1) & (n_cond <= 2),
             "3+ conditions": n_cond >= 3}
    for title, keep in {"A. Panel 27": panel == 27, "B. Training panels held out": panel != 27}.items():
        yy, hh = y[keep], house[keep]
        for a in LEVELS:
            event = yy > a
            best = log_loss_each(event, prob[CHOSEN, a][keep])
            for m in MODELS:
                p, e = prob[m, a][keep], excess[m, a][keep]
                loss = log_loss_each(event, p)
                # relative reduction in log loss
                cut, c_lo, c_hi = bootstrap_ratio(loss - best, loss, hh)
                r, r_lo, r_hi = bootstrap_ratio(e, np.maximum(yy - a, 0), hh)
                top = np.argsort(-p)[: int(0.05 * len(p))]
                rows.append({"test": title, "level": a, "events": event.sum(), "model": m,
                             "AUC": roc_auc_score(event, p), "caught in top 5%": event[top].sum() / event.sum(),
                             "loss cut %": 100 * cut, "low": 100 * c_lo, "high": 100 * c_hi,
                             "pred/actual $": r, "r_low": r_lo, "r_high": r_hi})
        a = 25_000
        for g, mask in masks.items():
            k = keep & mask
            if k.sum() == 0:
                continue
            for m in MODELS:
                r, lo, hi = bootstrap_ratio(excess[m, a][k], np.maximum(y[k] - a, 0), house[k])
                groups.append({"test": title, "group": g, "n": k.sum(), "model": m,
                               "pred/actual": r, "low": lo, "high": hi})
    return pd.DataFrame(rows), pd.DataFrame(groups)


def show(rows, groups):
    for title in rows["test"].unique():
        print(f"\n### {title}")
        print(rows[rows["test"] == title].drop(columns="test").round(3).to_string(index=False))
        g = groups[groups["test"] == title]
        text = g.apply(lambda s: f"{s['pred/actual']:.2f} ({s['low']:.2f}-{s['high']:.2f})", axis=1)
        print(g.assign(text=text).pivot(index=["group", "n"], columns="model", values="text").to_string())
