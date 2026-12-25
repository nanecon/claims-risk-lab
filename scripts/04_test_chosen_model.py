"""Total spending: selected model vs. baselines, on Panel 27 and on each held-out training panel."""

from pathlib import Path

from claims_risk.compare import compare, show
from claims_risk.pool import load_pool

ROOT = Path(__file__).resolve().parents[1]

rows, groups = compare(load_pool(ROOT / "data" / "raw"), "TOTEXPY2")
show(rows, groups)
rows.to_csv(ROOT / "reports" / "04_chosen_model.csv", index=False)
groups.to_csv(ROOT / "reports" / "04_by_group.csv", index=False)
