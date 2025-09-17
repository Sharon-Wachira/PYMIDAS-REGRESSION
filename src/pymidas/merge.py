"""merge.py – utilities to merge low- and high-frequency datasets"""

import pandas as pd

def merge_low_high(
    low_df: pd.DataFrame,
    high_df: pd.DataFrame,
    on: str,
    low_date_col: str,
    high_date_col: str,
    freq_ratio: int,
    how: str = "inner"
) -> pd.DataFrame:
    """
    Merge low- and high-frequency data into a single DataFrame aligned for MIDAS.

    Parameters
    ----------
    low_df : DataFrame
        Low-frequency dataset (e.g., annual GDP, quarterly savings).
    high_df : DataFrame
        High-frequency dataset (e.g., monthly EPU, daily returns).
    on : str
        Column name to merge keys on (e.g., 'country').
    low_date_col : str
        Date column in low_df.
    high_date_col : str
        Date column in high_df.
    freq_ratio : int
        Number of high-frequency periods per low-frequency period.
        (12 for monthly→annual, 90 for daily→quarterly, etc.)
    how : str
        Merge strategy (default 'inner').

    Returns
    -------
    DataFrame
        Low-frequency rows aligned with aggregated high-frequency predictors.
    """
    low_df = low_df.copy()
    high_df = high_df.copy()
    low_df[low_date_col] = pd.to_datetime(low_df[low_date_col])
    high_df[high_date_col] = pd.to_datetime(high_df[high_date_col])

    merged = []
    for key, low_group in low_df.groupby(on):
        high_group = high_df[high_df[on] == key].sort_values(high_date_col).reset_index(drop=True)
        high_group["block"] = high_group.index // freq_ratio
        agg = high_group.groupby("block").mean(numeric_only=True).reset_index()

        low_group = low_group.reset_index(drop=True)
        block_min = min(len(low_group), len(agg))
        merged_group = pd.concat([low_group.iloc[:block_min], agg.iloc[:block_min]], axis=1)
        merged.append(merged_group)

    return pd.concat(merged, ignore_index=True)
