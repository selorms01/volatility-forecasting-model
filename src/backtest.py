"""
Out-of-sample backtest: expanding-window monthly refits, comparing GARCH(1,1),
EGARCH(1,1), and a naive "persistence" baseline (last month's realized
volatility used as next month's forecast) on their ability to forecast
realized volatility they haven't seen yet.

This mirrors how these models are actually evaluated in practice: an
in-sample fit that merely tracks history well is not informative on its
own — what matters is whether the forecast holds up against volatility the
model didn't get to see when it was fit.
"""

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from garch_models import fit_garch, fit_egarch, forecast_volatility


@dataclass
class BacktestResult:
    dates: list = field(default_factory=list)
    realized_vol: list = field(default_factory=list)
    garch_forecast: list = field(default_factory=list)
    egarch_forecast: list = field(default_factory=list)
    naive_forecast: list = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "date": self.dates,
            "realized_vol": self.realized_vol,
            "garch_forecast": self.garch_forecast,
            "egarch_forecast": self.egarch_forecast,
            "naive_forecast": self.naive_forecast,
        })


def run_backtest(df: pd.DataFrame, min_train_size: int = 750, refit_every: int = 21,
                  forecast_horizon: int = 21) -> BacktestResult:
    """
    df must have columns 'Date' and 'log_return_pct', sorted ascending.

    At each refit point t (every `refit_every` trading days, starting once at
    least `min_train_size` days of history are available):
      - Fit GARCH and EGARCH on all data up to t (expanding window).
      - Forecast annualized volatility for the next `forecast_horizon` days,
        averaged into a single forecast for that window.
      - Naive baseline: realized volatility over the *previous* `forecast_horizon`
        days, used as-is as the forecast for the next window (this is the
        standard "persistence" benchmark in volatility forecasting).
      - After the fact, compute realized volatility over the next
        `forecast_horizon` days as the target being forecast.
    """
    returns = df["log_return_pct"].reset_index(drop=True)
    dates = df["Date"].reset_index(drop=True)
    n = len(returns)

    result = BacktestResult()

    t = min_train_size
    while t + forecast_horizon <= n:
        train = returns.iloc[:t]

        garch_fit = fit_garch(train)
        egarch_fit = fit_egarch(train)

        garch_fc = forecast_volatility(garch_fit, horizon=forecast_horizon).mean()
        egarch_fc = forecast_volatility(egarch_fit, horizon=forecast_horizon).mean()

        prev_window = returns.iloc[max(0, t - forecast_horizon):t]
        naive_fc = prev_window.std() * np.sqrt(252)

        future_window = returns.iloc[t:t + forecast_horizon]
        realized = future_window.std() * np.sqrt(252)

        result.dates.append(dates.iloc[t])
        result.realized_vol.append(realized)
        result.garch_forecast.append(garch_fc)
        result.egarch_forecast.append(egarch_fc)
        result.naive_forecast.append(naive_fc)

        t += refit_every

    return result


def evaluate_forecasts(bt: BacktestResult) -> pd.DataFrame:
    """RMSE and MAE of each forecast method against realized volatility."""
    frame = bt.to_frame()
    rows = []
    for col in ["garch_forecast", "egarch_forecast", "naive_forecast"]:
        err = frame[col] - frame["realized_vol"]
        rmse = np.sqrt((err ** 2).mean())
        mae = err.abs().mean()
        rows.append({"model": col.replace("_forecast", ""), "RMSE": rmse, "MAE": mae})
    return pd.DataFrame(rows).set_index("model")
