"""
Main analysis: fits GARCH(1,1) and EGARCH(1,1) to S&P 500 returns, compares
in-sample fit statistics, runs an out-of-sample backtest against a naive
baseline, and saves plots to ../plots/.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from data_loader import load_returns, realized_volatility
from garch_models import fit_garch, fit_egarch, conditional_volatility
from backtest import run_backtest, evaluate_forecasts

PLOTS_DIR = "../plots"


def plot_returns_and_volatility(df, garch_res, egarch_res):
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    axes[0].plot(df["Date"], df["log_return_pct"], color="#333333", linewidth=0.6)
    axes[0].set_ylabel("Daily log return (%)")
    axes[0].set_title("S&P 500 Daily Returns (2014\u20132019)")
    axes[0].grid(True, alpha=0.3)

    rv = realized_volatility(df["log_return_pct"], window=21)
    axes[1].plot(df["Date"], rv, label="21-day realized volatility", color="gray", alpha=0.6, linewidth=1)
    axes[1].plot(df["Date"], conditional_volatility(garch_res), label="GARCH(1,1) fitted volatility", color="#1F3864")
    axes[1].plot(df["Date"], conditional_volatility(egarch_res), label="EGARCH(1,1) fitted volatility", color="#C00000", alpha=0.8)
    axes[1].set_ylabel("Annualized volatility (%)")
    axes[1].set_title("Fitted Conditional Volatility vs. Realized Volatility")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(f"{PLOTS_DIR}/fitted_volatility.png", dpi=150)
    plt.close(fig)


def plot_backtest(bt_frame, eval_table):
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(bt_frame["date"], bt_frame["realized_vol"], "o-", label="Realized volatility (actual, next 21d)", color="black", linewidth=1.5)
    ax.plot(bt_frame["date"], bt_frame["garch_forecast"], "s-", label="GARCH(1,1) forecast", color="#1F3864", alpha=0.8)
    ax.plot(bt_frame["date"], bt_frame["egarch_forecast"], "^-", label="EGARCH(1,1) forecast", color="#C00000", alpha=0.8)
    ax.plot(bt_frame["date"], bt_frame["naive_forecast"], "x--", label="Naive persistence forecast", color="gray", alpha=0.7)
    ax.set_ylabel("Annualized volatility (%)")
    ax.set_title("Out-of-Sample Volatility Forecasts vs. Realized Volatility\n(Expanding window, monthly refit, 21-day-ahead forecast)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(f"{PLOTS_DIR}/backtest_forecasts.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = load_returns("../data/sp500_2014_2019.csv")
    print(f"Loaded {len(df)} daily returns from {df['Date'].min().date()} to {df['Date'].max().date()}")

    print("\n=== In-Sample Model Fit ===")
    garch_res = fit_garch(df["log_return_pct"])
    egarch_res = fit_egarch(df["log_return_pct"])

    print(f"GARCH(1,1):  AIC={garch_res.aic:.2f}  BIC={garch_res.bic:.2f}  LogLik={garch_res.log_likelihood:.2f}")
    print(f"EGARCH(1,1): AIC={egarch_res.aic:.2f}  BIC={egarch_res.bic:.2f}  LogLik={egarch_res.log_likelihood:.2f}")
    print("\nGARCH(1,1) parameters:")
    print(garch_res.params)
    print("\nEGARCH(1,1) parameters:")
    print(egarch_res.params)

    print("\nGenerating fitted volatility plot...")
    plot_returns_and_volatility(df, garch_res, egarch_res)

    print("\n=== Out-of-Sample Backtest ===")
    print("Running expanding-window backtest (this refits models monthly, may take a moment)...")
    bt = run_backtest(df, min_train_size=750, refit_every=21, forecast_horizon=21)
    bt_frame = bt.to_frame()
    eval_table = evaluate_forecasts(bt)

    print(f"\nBacktest covers {len(bt_frame)} forecast windows from "
          f"{bt_frame['date'].min().date()} to {bt_frame['date'].max().date()}")
    print("\nForecast accuracy (lower is better):")
    print(eval_table.round(3))

    print("\nGenerating backtest plot...")
    plot_backtest(bt_frame, eval_table)

    print("\nDone. Plots saved to ../plots/")
