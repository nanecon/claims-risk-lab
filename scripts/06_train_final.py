"""Fit the model used by the API and write models/stop_loss.joblib.

--demo fits it on simulated people instead of MEPS (used in CI).
"""

import json
import sys
from pathlib import Path

from claims_risk import artifact
from claims_risk.demo import fake_people
from claims_risk.pool import PANELS, load_pool

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "stop_loss.joblib"

if "--demo" in sys.argv:
    people, source = fake_people(), "simulated people (demo)"
else:
    pool = load_pool(ROOT / "data" / "raw")
    people = pool[(pool["AGEY1X"] < 65) & (pool["PRVEVY1"] == 1)].reset_index(drop=True)
    source = f"MEPS Panels {', '.join(map(str, PANELS))}; under 65 with private insurance"

bundle = artifact.train(people, trained_on=source)
artifact.save(bundle, OUT)

# round trip
again = artifact.load(OUT)
sample = people.head(500)
for level in (25_000, 50_000, 100_000):
    old, new = artifact.score(bundle, sample, level), artifact.score(again, sample, level)
    assert (old[0] == new[0]).all() and (old[1] == new[1]).all()
print(json.dumps(bundle["info"], indent=2))
print("Saved", OUT.relative_to(ROOT), f"({OUT.stat().st_size / 1e6:.1f} MB)")
