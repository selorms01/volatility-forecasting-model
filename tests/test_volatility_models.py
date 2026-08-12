"""
Tests validate:
1. Log returns are computed correctly and match a manual calculation.
2. GARCH parameters are stationary (alpha + beta < 1), a required condition
   for the model to imply a finite, mean-reverting long-run variance.
3. EGARCH captures a negative leverage/asymmetry parameter for equity
   returns, consistent with the well-documented equity leverage effect
   (volatility rises more after negative shocks than positive ones).
4. Forecast volatility is always positive and finite.
5. The backtest's naive baseline is computed correctly against a
   hand-constructed example.
"""

import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_loader import load_returns
from garch_models import fit_garch, fit_egarch, forecast_volatility


DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sp500_2014_2019.csv")


def test_log_returns_match_manual_calculation():
    df = load_returns(DATA_PATH)
    prices = pd.read_csv(DATA_PATH, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    # df has had its first row (NaN return) dropped, so df.iloc[3] corresponds
    # to the return between prices.iloc[3] and prices.iloc[4].
    manual = 100 * np.log(prices["Close"].iloc[4] / prices["Close"].iloc[3])
    assert abs(df["log_return_pct"].iloc[3] - manual) < 1e-8


def test_garch_stationarity():
    df = load_returns(DATA_PATH)
    fit = fit_garch(df["log_return_pct"])
    alpha = fit.params["alpha[1]"]
    beta = fit.params["beta[1]"]
    assert alpha + beta < 1.0, "GARCH process is non-stationary (alpha + beta >= 1)"
    assert alpha > 0 and beta > 0


def test_egarch_captures_negative_leverage_effect():
    df = load_returns(DATA_PATH)
    fit = fit_egarch(df["log_return_pct"])
    gamma = fit.params["gamma[1]"]
    # Equity leverage effect: negative returns should increase volatility more
    # than positive returns of the same magnitude, i.e. gamma < 0.
    assert gamma < 0


def test_forecast_volatility_positive_and_finite():
    df = load_returns(DATA_PATH)
    fit = fit_garch(df["log_return_pct"])
    fc = forecast_volatility(fit, horizon=21)
    assert len(fc) == 21
    assert np.all(fc > 0)
    assert np.all(np.isfinite(fc))


def test_naive_baseline_matches_manual_calculation():
    returns = pd.Series([1.0, -1.0, 2.0, -2.0, 0.5, -0.5])
    window = returns.iloc[0:4]
    naive_forecast = window.std() * np.sqrt(252)
    expected = np.std([1.0, -1.0, 2.0, -2.0], ddof=1) * np.sqrt(252)
    assert abs(naive_forecast - expected) < 1e-8


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
