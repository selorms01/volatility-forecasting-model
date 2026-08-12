# Volatility Forecasting Model (GARCH / EGARCH)

Fits GARCH(1,1) and EGARCH(1,1) models to S&P 500 daily returns and evaluates
their out-of-sample forecasting power against a naive persistence baseline.

## What this project demonstrates

- **Time series volatility modeling**: fitting conditional heteroskedasticity
  models (GARCH, EGARCH) to real financial return data.
- **Asymmetric volatility (leverage effect)**: EGARCH allows negative and
  positive shocks to affect volatility differently — a well-documented
  feature of equity markets that plain GARCH cannot capture.
- **Honest out-of-sample evaluation**: an expanding-window backtest with
  monthly refits, comparing forecasts against volatility the models did not
  see when fit, rather than reporting only in-sample fit quality.
- **Statistical correctness checks**: stationarity conditions, sign of the
  leverage parameter, and baseline sanity checks are all unit tested.

## Data

Real S&P 500 daily closing prices, 2014-01-02 to 2019-12-23, sourced from
the public dataset [fja05680/dow-sp500-100-years](https://github.com/fja05680/dow-sp500-100-years)
(originally from Yahoo Finance). This window was chosen deliberately: it
includes a long calm stretch (2017), the February 2018 volatility spike
("Volmageddon"), and the Q4 2018 selloff — real volatility clustering
events, not just noise.

## Project structure

```
volatility-forecasting-model/
├── src/
│   ├── data_loader.py    # Load prices, compute log returns
│   ├── garch_models.py   # GARCH/EGARCH fitting and forecasting
│   ├── backtest.py       # Expanding-window out-of-sample backtest
│   └── analysis.py       # Runs everything, generates plots
├── tests/
│   └── test_volatility_models.py
├── plots/
│   ├── fitted_volatility.png
│   └── backtest_forecasts.png
├── data/
│   └── sp500_2014_2019.csv
├── requirements.txt
└── README.md
```

## Methodology

**GARCH(1,1):** `sigma_t^2 = omega + alpha * eps_{t-1}^2 + beta * sigma_{t-1}^2`.
Captures volatility clustering (large moves cluster together) but treats
positive and negative shocks symmetrically.

**EGARCH(1,1):** models `log(sigma_t^2)` with an asymmetric response term, so
a negative return of a given size can raise forecast volatility more than a
positive return of the same size (the equity leverage effect).

**Backtest design:** starting after 750 trading days of history, the models
are refit monthly on an expanding window and used to forecast the average
annualized volatility over the following 21 trading days. This is compared
against (a) the realized volatility that actually occurred over that window,
and (b) a naive baseline that simply uses last month's realized volatility
as the forecast for next month — the standard benchmark in the volatility
forecasting literature, since volatility is highly persistent and this naive
approach is a genuinely hard baseline to beat.

## Results

**In-sample fit** (all 1,504 trading days, 2014–2019):

| Model | AIC | BIC | Log-Likelihood |
|---|---|---|---|
| GARCH(1,1) | 3296.09 | 3317.35 | -1644.05 |
| EGARCH(1,1) | 3182.01 | 3208.59 | -1586.01 |

EGARCH fits noticeably better in-sample (lower AIC/BIC). Its estimated
asymmetry parameter (gamma = -0.24) is negative, confirming the expected
leverage effect: negative shocks increase forecast volatility more than
positive shocks of the same size.

**Out-of-sample backtest** (35 monthly forecast windows, Dec 2016 – Oct 2019):

| Model | RMSE | MAE |
|---|---|---|
| GARCH(1,1) | 6.725 | 5.496 |
| EGARCH(1,1) | 6.352 | 5.133 |
| Naive (persistence) | 7.003 | **4.942** |

EGARCH has the best RMSE of the three, consistent with its better in-sample
fit and its ability to react asymmetrically to large moves. However, the
naive persistence baseline actually has the **best MAE** — it's a strong,
well-known benchmark in volatility forecasting precisely because volatility
is highly autocorrelated, and it should not be dismissed just because a more
sophisticated model exists. This is reported honestly rather than only
showing the metric where GARCH/EGARCH win: a real evaluation should show
where a fancier model does and doesn't earn its complexity.

## Running it

```bash
pip install -r requirements.txt
cd src
python analysis.py                    # fits models, runs backtest, saves plots
cd ../tests
pytest test_volatility_models.py -v   # correctness tests
```

## Possible extensions

- Student's t or skewed-t error distributions (equity returns have fat tails;
  GARCH with a normal distribution can misprice tail risk)
- GJR-GARCH as an alternative asymmetric specification, compared to EGARCH
- Realized volatility (from intraday data) as a more precise evaluation
  target than the close-to-close proxy used here
- Value-at-Risk backtesting (Kupiec test) using the fitted conditional
  volatility to assess risk-model adequacy, not just point forecast accuracy
