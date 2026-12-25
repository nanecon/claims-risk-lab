"""Load MEPS data."""

import zipfile

import pandas as pd


def load_meps(zip_path):
    """Read the Stata file inside a MEPS zip."""
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".dta")]
        if len(names) != 1:
            raise ValueError(f"Expected one .dta file, found: {names}")
        with z.open(names[0]) as f:
            df = pd.read_stata(f, convert_categoricals=False)
    df.columns = df.columns.str.upper()
    return df


def keep_both_years(df):
    """Keep people with data in both years.

    Negative amounts are MEPS missing codes. YEARIND == 1: in the survey both years.
    """
    keep = (df["YEARIND"] == 1) & (df["TOTEXPY1"] >= 0) & (df["TOTEXPY2"] >= 0)
    return df[keep].copy()
