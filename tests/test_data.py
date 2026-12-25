import pandas as pd

from claims_risk.data import keep_both_years


def test_keep_both_years_drops_missing_codes():
    df = pd.DataFrame(
        {
            "YEARIND": [1, 2, 3, 1],
            "TOTEXPY1": [100, 50, -1, 0],
            "TOTEXPY2": [200, -1, 80, 0],
        }
    )
    out = keep_both_years(df)
    # The 1st and 4th people stay; a true $0 must not be dropped
    assert out["TOTEXPY2"].tolist() == [200, 0]
