"""Pick a model by leave-one-panel-out on Panels 21, 22, 23 and 26.

Score: log loss divided by the log loss of a constant prediction, averaged over the three
spending levels. Panel 27 is not touched here.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from claims_risk.evaluate import log_loss_each
from claims_risk.features import make_features
from claims_risk.flexible import Average, FlexibleTail, boosting, spline_logit
from claims_risk.models import AgeSpendingGroups, PriorSpendingGroups, TailModel
from claims_risk.pool import load_pool

ROOT = Path(__file__).resolve().parents[1]
LEVELS = [25_000, 50_000, 100_000]
PANELS = [21, 22, 23, 26]

CANDIDATES = {
    "Prior-spending groups": PriorSpendingGroups,
    "Age x spending groups": AgeSpendingGroups,
    "Tail model (current)": TailModel,
    "Logistic + personal tail": lambda: FlexibleTail(personal=True),
    "Spline": lambda: FlexibleTail(spline_logit),
    "Spline + personal tail": lambda: FlexibleTail(spline_logit, personal=True),
    "Boosting": lambda: FlexibleTail(boosting),
    "Boosting + personal tail": lambda: FlexibleTail(boosting, personal=True),
    "Average of last spline and boosting": lambda: Average(
        FlexibleTail(spline_logit, personal=True), FlexibleTail(boosting, personal=True)),
}

pool = load_pool(ROOT / "data" / "raw", PANELS)
X, y, panel = make_features(pool), pool["TOTEXPY2"].to_numpy(float), pool["PANEL"].to_numpy()

rows = []
for held_out in PANELS:
    train, test = panel != held_out, panel == held_out
    for name, make in CANDIDATES.items():
        model = make().fit(X[train], y[train])
        for a in LEVELS:
            event, p = y[test] > a, model.prob_above(X[test], a)
            flat = log_loss_each(event, np.full(test.sum(), event.mean())).mean()
            rows.append({
                "panel": held_out, "model": name, "level": a,
                "relative loss": log_loss_each(event, p).mean() / flat,
                "AUC": roc_auc_score(event, p),
                "pred/actual $": model.expected_excess(X[test], a).sum() / np.maximum(y[test] - a, 0).sum(),
            })
res = pd.DataFrame(rows)
table = res.pivot_table(index="model", columns="level", values=["relative loss", "AUC", "pred/actual $"])
score = res.groupby("model")["relative loss"].mean().sort_values()
print("Average over held-out panels")
print(table.loc[score.index].round(4).to_string())
print("\nScore by held-out panel (lower is better)")
by_panel = res.pivot_table(index="model", columns="panel", values="relative loss").loc[score.index]
by_panel["average"] = score
print(by_panel.round(4).to_string())
print("\nChosen:", score.index[0])
res.to_csv(ROOT / "reports" / "03_choose_model.csv", index=False)
