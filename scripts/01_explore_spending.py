"""Distribution of 2023 spending (Panel 27)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from claims_risk.data import keep_both_years, load_meps
from claims_risk.summary import share_zero, top_share, weighted_mean, weighted_quantile

ROOT = Path(__file__).resolve().parents[1]

raw = load_meps(ROOT / "data" / "raw" / "h252dta.zip")
df = keep_both_years(raw)
print(f"People in file: {len(raw):,}   with both years: {len(df):,}")

y = df["TOTEXPY2"].to_numpy(float)
w = df["LONGWT"].to_numpy(float)    # survey weight

zero = share_zero(y, w)
print(f"Zero spending:    {zero:.1%}")
print(f"Mean:             ${weighted_mean(y, w):,.0f}")
print(f"Median:           ${weighted_quantile(y, w, 0.5):,.0f}")
print(f"90th percentile:  ${weighted_quantile(y, w, 0.9):,.0f}")
print(f"99th percentile:  ${weighted_quantile(y, w, 0.99):,.0f}")
print(f"Largest:          ${y.max():,.0f}")
for t in (0.01, 0.05, 0.10):
    print(f"Top {t:.0%} of people account for {top_share(y, w, t):.1%} of spending")
print(f"People above $100,000 (unweighted count): {(y > 100_000).sum()}")

# positive spending only
pos = y > 0
fig, ax = plt.subplots(figsize=(8, 4.5))
bins = np.logspace(0, 6, 49)
ax.hist(y[pos], bins=bins, weights=w[pos] / w.sum() * 100, color="#2a6f97")
ax.set_xscale("log")
top = ax.get_ylim()[1] * 1.12
ax.set_ylim(0, top)
for value, name in [
    (weighted_quantile(y, w, 0.5), "Median"),
    (weighted_mean(y, w), "Mean"),
]:
    ax.axvline(value, color="#c8553d", lw=1.5)
    side, ha = (0.93, "right") if name == "Median" else (1.07, "left")
    ax.text(value * side, top * 0.94, f"{name} ${value:,.0f}", ha=ha, color="#c8553d")
ax.set_xticks([1, 10, 100, 1e3, 1e4, 1e5, 1e6])
ax.set_xticklabels(["$1", "$10", "$100", "$1K", "$10K", "$100K", "$1M"])
ax.set_xlabel("Total health spending in 2023 (log scale)")
ax.set_ylabel("Share of population (%)")
ax.set_title(f"Total health spending per person, 2023 ({zero:.0%} with $0 not shown)", loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = ROOT / "reports" / "figures" / "01_spending_2023.png"
fig.savefig(out, dpi=150)
print("Saved", out.relative_to(ROOT))
