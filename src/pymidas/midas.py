"""midas.py - Generalised MIDAS regression utilities (ready-to-use)

This module provides:
- beta_weights(theta, k): parametric Beta-function weights
- midas_transform(x_high, weights, freq_ratio): aggregate high-frequency series
- MIDASRegression: regression model with multiple high-frequency predictors
- train_test_split: frequency-agnostic train/test splitting
- evaluate: regression metrics

Design goals:
- Clear, well-documented functions for users new to MIDAS
- Frequency-agnostic: user supplies `freq_ratio` (high-per-low observations)
- Support for multiple high-frequency predictors
- Simple, robust defaults but fully configurable
"""

from __future__ import annotations
import numpy as np
from scipy import optimize, stats
from typing import Sequence, List, Tuple, Optional, Union

# -----------------------------
# Beta weights
# -----------------------------
def beta_weights(theta: Tuple[float, float], k: int) -> np.ndarray:
    """Compute normalized Beta weights of length k.

    Parameters
    ----------
    theta : tuple(float, float)
        (theta1, theta2) shape parameters for the Beta-style weighting.
    k : int
        Number of lags (length of weight vector).
    """
    theta1, theta2 = float(theta[0]), float(theta[1])
    i = np.arange(1, k + 1, dtype=float)
    w = (i / k) ** (theta1 - 1.0) * ((k - i) / k) ** (theta2 - 1.0)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    s = w.sum()
    if s == 0:
        return np.ones(k, dtype=float) / float(k)
    return w / s

# -----------------------------
# MIDAS transform
# -----------------------------
def midas_transform(x_high: Sequence[float], weights: Sequence[float], freq_ratio: int) -> np.ndarray:
    """Aggregate high-frequency series into low-frequency observations using `weights`.

    The function partitions the high-frequency series into consecutive blocks of length
    `freq_ratio` (number of high-frequency obs per low-frequency period), then for each block
    computes a weighted sum of the last `k = len(weights)` points of the block. If a block
    contains fewer than `k` points (edge case), it pads the left side with the block's first value.

    Parameters
    ----------
    x_high : array-like
        High-frequency time series (ordered chronologically).
    weights : array-like
        MIDAS weights (length k).
    freq_ratio : int
        Number of high-frequency observations per one low-frequency period.
    """
    x = np.asarray(x_high, dtype=float)
    if freq_ratio <= 0:
        raise ValueError("freq_ratio must be a positive integer")
    k = len(weights)
    if k <= 0:
        raise ValueError("weights must have positive length")
    n_blocks = x.size // freq_ratio  # full blocks only
    out = []
    for b in range(n_blocks):
        block = x[b * freq_ratio : (b + 1) * freq_ratio]
        if block.size == 0:
            out.append(0.0)
            continue
        if block.size >= k:
            slice_ = block[-k:]
        else:
            # left-pad with first observation in the block
            pad = np.full(k - block.size, block[0], dtype=float)
            slice_ = np.concatenate([pad, block])[-k:]
        out.append(float(np.dot(weights, slice_)))
    return np.array(out, dtype=float)

# -----------------------------
# Train/Test split utility
# -----------------------------
def train_test_split(
    y_low: Sequence[float],
    hf_list: Union[Sequence[float], List[Sequence[float]]],
    *annual_vars: Sequence[float],
    test_size: Union[float, int] = 0.2,
    freq_ratio: int = 12,
):
    """Split low- and high-frequency data into train/test sets aligned by periods.

    Parameters
    ----------
    y_low : array-like
        Low-frequency target series (length N_low).
    hf_list : array-like or list of array-like
        One or more high-frequency series (length ~ N_low * freq_ratio).
    annual_vars : array-like
        Additional low-frequency covariates aligned with y_low.
    test_size : float or int
        If float in (0,1): fraction of low-frequency observations used for test.
        If int: number of low-frequency observations used for test.
    freq_ratio : int
        Number of high-frequency observations per low-frequency period.

    Returns
    -------
    (y_train, hf_train_list, annual_train_list), (y_test, hf_test_list, annual_test_list)
    """
    y = np.asarray(y_low, dtype=float)
    if isinstance(hf_list, (list, tuple)) and len(hf_list) > 0 and not isinstance(hf_list[0], (float, int, np.floating, np.integer)):
        hf_arrs = [np.asarray(h, dtype=float) for h in hf_list]
    else:
        # single hf series passed directly
        hf_arrs = [np.asarray(hf_list, dtype=float)]

    if isinstance(test_size, float):
        if not (0 < test_size < 1):
            raise ValueError("test_size float must be between 0 and 1")
        n_test = max(1, int(round(test_size * len(y))))
    else:
        n_test = int(test_size)

    if n_test >= len(y):
        raise ValueError("test_size is too large — must be smaller than the number of low-frequency observations")

    # Low-frequency split
    y_train = y[:-n_test]
    y_test = y[-n_test:]

    # Annual covariates split
    annual_train = [np.asarray(v, dtype=float)[:-n_test] for v in annual_vars]
    annual_test = [np.asarray(v, dtype=float)[-n_test:] for v in annual_vars]

    # High-frequency split: number of high-frequency points in test
    n_high_test = n_test * freq_ratio
    hf_train = [h[:-n_high_test] for h in hf_arrs]
    hf_test = [h[-n_high_test:] for h in hf_arrs]

    return (y_train, hf_train, annual_train), (y_test, hf_test, annual_test)

# -----------------------------
# MIDAS Regression model
# -----------------------------
class MIDASRegression:
    """Simple MIDAS regression supporting multiple high-frequency predictors.

    Notes
    -----
    - This implementation focuses on clarity and ease of use rather than exhaustive econometric features.
    - It fits parameters by minimizing the sum of squared errors (L-BFGS-B).
    - Each high-frequency predictor has its own MIDAS coefficient (gamma) and two theta parameters
      that define the Beta-style weight shape.
    """

    def __init__(self, max_lags: int = 6, freq_ratio: int = 12):
        self.max_lags = int(max_lags)
        self.freq_ratio = int(freq_ratio)
        self.params: Optional[np.ndarray] = None
        self.weights_list: List[np.ndarray] = []
        self.fitted: bool = False
        self.optimization_result = None
        self._n_annual = 0
        self._n_hf = 0

    def _objective(self, p, y, annual_vars, hf_arrs, max_lags, freq_ratio):
        # parameter layout:
        # [intercept, beta_1..beta_m, gamma_1..gamma_r, theta1_1, theta2_1, ..., theta1_r, theta2_r]
        intercept = p[0]
        m = len(annual_vars)
        r = len(hf_arrs)
        betas = p[1 : 1 + m] if m > 0 else np.array([])
        gammas = p[1 + m : 1 + m + r] if r > 0 else np.array([])
        thetas = p[1 + m + r :]

        # build aggregated hf series for each predictor
        Zs = []
        for j in range(r):
            theta1 = thetas[2 * j]
            theta2 = thetas[2 * j + 1]
            w = beta_weights((theta1, theta2), max_lags)
            z = midas_transform(hf_arrs[j], w, freq_ratio)
            Zs.append(z)

        # align lengths
        min_len = min(len(y), *(len(v) for v in annual_vars), *(len(z) for z in Zs))
        if min_len <= 0:
            return 1e12

        y_fit = y[:min_len]
        X_parts = [v[:min_len] for v in annual_vars] + [z[:min_len] for z in Zs]
        if X_parts:
            X = np.column_stack(X_parts)
            pred = intercept + np.dot(X, np.concatenate([betas, gammas]))
        else:
            pred = np.full(min_len, intercept)
        resid = y_fit - pred
        return float(np.sum(resid ** 2))

    def fit(self, y_low, hf_list, *annual_vars, initial_thetas: Tuple[float, float] = (0.1, 2.0)):
        """Fit the MIDAS model.

        Parameters
        ----------
        y_low : array-like
            Low-frequency target series.
        hf_list : array-like or list of array-like
            High-frequency predictors (one or many).
        annual_vars : array-like
            Optional low-frequency covariates.
        initial_thetas : tuple
            Initial (theta1, theta2) for each HF predictor (same starting pair used for all).
        """
        y = np.asarray(y_low, dtype=float)
        annual_vars = [np.asarray(v, dtype=float) for v in annual_vars]

        # normalize hf_list to list
        if isinstance(hf_list, (list, tuple)) and len(hf_list) > 0 and not isinstance(hf_list[0], (float, int, np.floating, np.integer)):
            hf_arrs = [np.asarray(hf, dtype=float) for hf in hf_list]
        else:
            hf_arrs = [np.asarray(hf_list, dtype=float)]

        m = len(annual_vars)
        r = len(hf_arrs)
        self._n_annual = m
        self._n_hf = r

        # build initial parameter vector
        p0 = [float(np.nanmean(y))] + [0.0] * m + [0.0] * r + list(initial_thetas) * r
        # bounds: no bounds for intercept/betas/gammas; thetas positive
        bounds = [(-np.inf, np.inf)] * (1 + m + r) + [(1e-6, 1e3)] * (2 * r)

        res = optimize.minimize(
            self._objective,
            p0,
            args=(y, annual_vars, hf_arrs, self.max_lags, self.freq_ratio),
            method="L-BFGS-B",
            bounds=bounds,
        )
        self.optimization_result = res
        self.params = res.x
        self.fitted = True

        # store weights for each hf predictor using final thetas
        self.weights_list = []
        thetas = self.params[1 + m + r :]
        for j in range(r):
            theta1 = thetas[2 * j]
            theta2 = thetas[2 * j + 1]
            w = beta_weights((theta1, theta2), self.max_lags)
            self.weights_list.append(w)

        return self

    def predict(self, hf_list, *annual_vars) -> np.ndarray:
        """Predict low-frequency values for provided hf_list and annual covariates.

        Notes:
        - The hf_list should contain series long enough to produce predictions for the
          desired low-frequency periods. Predictions are aligned by taking the minimal
          overlapping length across inputs.
        """
        if not self.fitted:
            raise RuntimeError("Model must be fitted before calling predict()")

        if isinstance(hf_list, (list, tuple)) and len(hf_list) > 0 and not isinstance(hf_list[0], (float, int, np.floating, np.integer)):
            hf_arrs = [np.asarray(hf, dtype=float) for hf in hf_list]
        else:
            hf_arrs = [np.asarray(hf_list, dtype=float)]

        annual_vars = [np.asarray(v, dtype=float) for v in annual_vars]
        m = len(annual_vars)
        r = len(hf_arrs)

        intercept = self.params[0]
        betas = self.params[1 : 1 + m] if m > 0 else np.array([])
        gammas = self.params[1 + m : 1 + m + r] if r > 0 else np.array([])

        # compute aggregated Zs using stored weights (if available) otherwise compute from thetas
        if self.weights_list and len(self.weights_list) == r:
            Zs = [midas_transform(hf_arrs[j], self.weights_list[j], self.freq_ratio) for j in range(r)]
        else:
            # fallback: compute weights from params
            thetas = self.params[1 + m + r :]
            Zs = []
            for j in range(r):
                theta1 = thetas[2 * j]
                theta2 = thetas[2 * j + 1]
                w = beta_weights((theta1, theta2), self.max_lags)
                Zs.append(midas_transform(hf_arrs[j], w, self.freq_ratio))

        # align lengths and compute prediction
        min_len = min(*(len(v) for v in annual_vars) if annual_vars else [np.inf], *(len(z) for z in Zs) if Zs else [np.inf])
        if min_len == np.inf:
            # no predictors provided -> constant prediction
            return np.full(1, intercept)
        preds = np.full(min_len, intercept, dtype=float)
        for i in range(m):
            preds += betas[i] * annual_vars[i][:min_len]
        for j in range(r):
            preds += gammas[j] * Zs[j][:min_len]
        return preds

    def summary(self, var_names: Optional[List[str]] = None, hf_names: Optional[List[str]] = None) -> None:
        """Print a concise summary of fitted parameters and MIDAS weights."""
        if not self.fitted:
            print("Model not fitted") 
            return
        m = self._n_annual
        r = self._n_hf
        print("MIDAS Regression Summary\n" + "-" * 50)
        print(f"Intercept: {self.params[0]:.6f}")
        if var_names and m > 0:
            for i, name in enumerate(var_names):
                print(f"{name} (beta): {self.params[1 + i]:.6f}")
        if r > 0:
            gammas = self.params[1 + m : 1 + m + r]
            thetas = self.params[1 + m + r :]
            for j in range(r):
                name = hf_names[j] if (hf_names and j < len(hf_names)) else f"HF{j+1}"
                print(f"{name} (gamma): {gammas[j]:.6f}") 
                t1 = thetas[2 * j]; t2 = thetas[2 * j + 1]
                print(f"  theta1={t1:.4f}, theta2={t2:.4f}") 
                print(f"  weights (k={self.max_lags}): {np.round(self.weights_list[j],4)}")
        print("-" * 50)

# -----------------------------
# Evaluate metrics
# -----------------------------
def evaluate(y_true: Sequence[float], y_pred: Sequence[float]) -> dict:
    """Compute simple regression/forecasting metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if mask.sum() == 0:
        return {}
    y_true = y_true[mask]; y_pred = y_pred[mask]
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    r2 = float(1 - mse / np.var(y_true)) if np.var(y_true) != 0 else float('nan')
    pearson_r = float(stats.pearsonr(y_true, y_pred)[0]) if len(y_true) > 1 else float('nan')
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2, "Pearson_r": pearson_r}
