# pymidas-regression

A general-purpose Python library for **MIDAS (Mixed Data Sampling) regression**.

## Features
- MIDAS regression with multiple high-frequency predictors
- General `freq_ratio` design (works for annual↔monthly, quarterly↔daily, etc.)
- Flexible train/test split for mixed-frequency data
- Data merging helper (`merge_low_high`) to align datasets
- Evaluation metrics (MSE, RMSE, MAE, R², Pearson correlation)

## Install
```bash
pip install pymidas
```

## Example
```python
from pymidas import MIDASRegression, train_test_split, merge_low_high

# Fit MIDAS regression with low- and high-frequency data
model = MIDASRegression(max_lags=6, freq_ratio=12)
model.fit(y_low, [x_high1, x_high2], covariate)

pred = model.predict([x_high1, x_high2], covariate)
model.summary(var_names=["covariate"], hf_names=["EPU","Inflation"])
```
