"""Stack MEPS panels in 2023 dollars."""

import pandas as pd

from claims_risk.data import keep_both_years, load_meps

# panel: (file, first year, second year)
# 24 and 25 are skipped because they include 2020; 28 is held back
PANELS = {
    21: ("h202dta.zip", 2016, 2017),
    22: ("h210dta.zip", 2017, 2018),
    23: ("h217dta.zip", 2018, 2019),
    26: ("h244dta.zip", 2021, 2022),
    27: ("h252dta.zip", 2022, 2023),
}

# PCE-Health price index, 2017 = 100
# Source: https://meps.ahrq.gov/about_meps/Price_Index.shtml
PCE_HEALTH = {
    2016: 98.349, 2017: 100.000, 2018: 101.745, 2019: 103.247,
    2021: 107.572, 2022: 110.240, 2023: 113.120,
}

MONEY = ["TOTEXP", "TOTPRV", "RXEXP"]
KEEP = [
    "DUPERSID", "LONGWT", "VARSTR", "VARPSU", "YEARIND", "AGEY1X", "SEX",
    "TOTEXPY1", "TOTEXPY2", "TOTPRVY1", "TOTPRVY2", "RXEXPY1",
    "OBTOTVY1", "ERTOTY1", "IPDISY1", "RTHLTH2", "PRVEVY1", "INSCOVY1",
    "DIABDXY1_M18", "HIBPDXY1", "CHDDXY1", "STRKDXY1", "EMPHDXY1", "ARTHDXY1",
]


def to_2023_dollars(amount, year):
    return amount * PCE_HEALTH[2023] / PCE_HEALTH[year]


def prepare_panel(raw, panel, year1, year2):
    # renamed in 2018
    df = raw.rename(columns={"DIABDXY1": "DIABDXY1_M18"})[KEEP]
    df = keep_both_years(df)
    df = df[df["AGEY1X"] >= 0].copy()
    for name in MONEY:
        for suffix, year in [("Y1", year1), ("Y2", year2)]:
            if name + suffix in df:
                df[name + suffix] = to_2023_dollars(df[name + suffix], year)
    df["PANEL"] = panel
    # household ids repeat across panels
    df["HOUSE"] = str(panel) + "_" + df["DUPERSID"].astype(str).str[:-3]
    return df


def load_pool(folder, panels=PANELS):
    parts = []
    for p in panels:
        file, y1, y2 = PANELS[p]
        parts.append(prepare_panel(load_meps(folder / file), p, y1, y2))
    return pd.concat(parts, ignore_index=True)
