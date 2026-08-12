"""
GARCH(1,1) and EGARCH(1,1) volatility models, fit via the `arch` package.

GARCH(1,1):   sigma_t^2 = omega + alpha * eps_{t-1}^2 + beta * sigma_{t-1}^2
  Captures volatility clustering (large moves follow large moves) but is
  symmetric: a positive and negative shock of the same size affect
  volatility identically.

EGARCH(1,1):  models log(sigma_t^2) as a function of past shocks, allowing
  positive and negative shocks to have asymmetric effects on volatility —
  which matters for equities, where the "leverage effect" means volatility
  tends to rise more after a negative return than after a positive one of
  the same size.
"""

from dataclasses import dataclass
from arch import arch_model
import pandas as pd
import numpy as np


@dataclass
class FitResult:
    model_name: str
    fitted_model: object
    aic: float
    bic: float
    log_likelihood: float
    params: pd.Series


def fit_garch(returns_pct: pd.Series, p: int = 1, q: int = 1) -> FitResult:
    """Fit a standard GARCH(p,q) model with a constant mean."""
    am = arch_model(returns_pct, mean="Constant", vol="GARCH", p=p, q=q, dist="normal")
    res = am.fit(disp="off")
    return FitResult(
        model_name=f"GARCH({p},{q})",
        fitted_model=res,
        aic=res.aic,
        bic=res.bic,
        log_likelihood=res.loglikelihood,
        params=res.params,
    )


def fit_egarch(returns_pct: pd.Series, p: int = 1, o: int = 1, q: int = 1) -> FitResult:
    """Fit an EGARCH(p,o,q) model, which allows asymmetric volatility response to shocks."""
    am = arch_model(returns_pct, mean="Constant", vol="EGARCH", p=p, o=o, q=q, dist="normal")
    res = am.fit(disp="off")
    return FitResult(
        model_name=f"EGARCH({p},{o},{q})",
        fitted_model=res,
        aic=res.aic,
        bic=res.bic,
        log_likelihood=res.loglikelihood,
        params=res.params,
    )


def forecast_volatility(fit_result: FitResult, horizon: int = 21) -> np.ndarray:
    """
    Forecast annualized volatility for the next `horizon` trading days.
    Returns a 1D array of length `horizon` of annualized volatility (%).

    Uses simulation-based forecasting rather than the analytic method: the
    `arch` package only supports analytic multi-step forecasts for plain
    GARCH, not for EGARCH (its asymmetric term has no closed-form multi-step
    expectation). Simulation works for both, so it's used uniformly here for
    a fair comparison between models.
    """
    fc = fit_result.fitted_model.forecast(horizon=horizon, method="simulation",
                                           simulations=2000, reindex=False)
    variance_forecast = fc.variance.values[-1]  # daily variance, in (pct)^2
    daily_vol_pct = np.sqrt(variance_forecast)
    annualized_vol_pct = daily_vol_pct * np.sqrt(252)
    return annualized_vol_pct


def conditional_volatility(fit_result: FitResult) -> pd.Series:
    """In-sample fitted conditional volatility (annualized %), aligned to the return series."""
    return fit_result.fitted_model.conditional_volatility * np.sqrt(252)
