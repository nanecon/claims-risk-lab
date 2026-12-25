"""Same comparison for people under 65 with private insurance in year 1.

The outcome is what private insurers paid in year 2. Same model as in 04, refitted on this
population with the same settings.
"""

from pathlib import Path

from claims_risk.compare import compare, show
from claims_risk.pool import load_pool

ROOT = Path(__file__).resolve().parents[1]

pool = load_pool(ROOT / "data" / "raw")
insured = pool[(pool["AGEY1X"] < 65) & (pool["PRVEVY1"] == 1)].reset_index(drop=True)
print("people by panel:", insured["PANEL"].value_counts().sort_index().to_dict())
kept = (insured["TOTPRVY2"] > 0).mean()
print(f"insurer paid something in year 2: {kept:.1%}; mean ${insured['TOTPRVY2'].mean():,.0f}")

rows, groups = compare(insured, "TOTPRVY2")
show(rows, groups)
rows.to_csv(ROOT / "reports" / "05_privately_insured.csv", index=False)
groups.to_csv(ROOT / "reports" / "05_by_group.csv", index=False)
