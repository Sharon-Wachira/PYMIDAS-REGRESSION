import pandas as pd
from pymidas import merge_low_high

low_df = pd.DataFrame({"country":["A"]*3,
                       "date":pd.date_range("2000","2003",freq="Y"),
                       "y":[1,2,3]})

high_df = pd.DataFrame({"country":["A"]*36,
                        "date":pd.date_range("2000","2003",freq="M"),
                        "EPU":range(36)})

merged = merge_low_high(low_df, high_df, on="country", low_date_col="date", high_date_col="date", freq_ratio=12)
print(merged.head())
