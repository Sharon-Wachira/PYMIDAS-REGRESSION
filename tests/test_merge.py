import pandas as pd
from pymidas import merge_low_high

def test_merge_low_high():
    low_df = pd.DataFrame({"country":["A"]*2,"date":pd.date_range("2000","2002",freq="Y"),"y":[1,2]})
    high_df = pd.DataFrame({"country":["A"]*24,"date":pd.date_range("2000","2002",freq="M"),"x":range(24)})
    merged = merge_low_high(low_df, high_df, on="country", low_date_col="date", high_date_col="date", freq_ratio=12)
    assert "x" in merged.columns
