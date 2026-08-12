"""
Load S&P 500 price data and compute log returns.

Data source: real S&P 500 daily closing prices (1927-2019), sourced from
Yahoo Finance via the public GitHub dataset fja05680/dow-sp500-100-years
(https://github.com/fja05680/dow-sp500-100-years). This project uses the
2014-01-02 to 2019-12-23 subset, which includes both a calm period (2017)
and two real volatility spikes (Feb 2018 "Volmageddon", Q4 2018 selloff) —
useful for evaluating whether a GARCH model actually captures volatility
clustering rather than just fitting noise.
"""

import pandas as pd
import numpy as np


def load_returns(csv_path: str = "../data/sp500_2014_2019.csv") -> pd.DataFrame:
    """Load prices and compute daily log returns (in percent, as is standard for GARCH fitting)."""
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    df["log_return_pct"] = 100 * np.log(df["Close"] / df["Close"].shift(1))
    df = df.dropna().reset_index(drop=True)
    return df


def realized_volatility(returns_pct: pd.Series, window: int = 21) -> pd.Series:
    """
    Rolling realized volatility (annualized), used as a proxy for 'true' volatility
    against which model forecasts are compared. 21 trading days ~ 1 month.
    """
    return returns_pct.rolling(window).std() * np.sqrt(252)
