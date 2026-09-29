import numpy as np
from scipy.stats import norm
from typing import Dict


def frobenius_loss(cov_pred: np.ndarray, cov_realized: np.ndarray) -> float:
    """Squared Frobenius loss LF_t = Tr[(cov_t - rcov_t)'(cov_t - rcov_t)].

    Equals the sum of squared element-wise differences.
    """
    diff = cov_pred - cov_realized
    return float(np.trace(diff.T @ diff))


def frobenius_loss_series(
    cov_preds: np.ndarray,
    cov_realized: Dict[str, np.ndarray],
    dates: list,
) -> np.ndarray:
    """Compute per-day Frobenius loss for a series of covariance predictions.

    Parameters
    ----------
    cov_preds : np.ndarray of shape (T, N, N)
    cov_realized : dict mapping date string -> (N, N) array
    dates : list of date strings of length T

    Returns
    -------
    np.ndarray of shape (T,) with per-day losses (NaN when realized unavailable)
    """
    losses = []
    for i, d in enumerate(dates):
        d_str = str(d) if not isinstance(d, str) else d
        rcov = cov_realized.get(d_str)
        if rcov is None:
            losses.append(np.nan)
        else:
            losses.append(frobenius_loss(cov_preds[i], rcov))
    return np.array(losses)


def portfolio_variance_forecast(cov_forecast: np.ndarray, weights: np.ndarray) -> float:
    """Compute portfolio variance: sigma^2_p = w' cov w."""
    return float(weights @ cov_forecast @ weights)


def var_forecast(
    cov_forecast: np.ndarray,
    weights: np.ndarray,
    alpha: float = 0.95,
) -> float:
    """Compute one-day-ahead VaR as positive loss threshold.

    VaR_alpha = z_alpha * sigma_p,  z_alpha = Phi^{-1}(alpha).
    Convention: positive magnitude; violation when r_p < -VaR.
    """
    sigma_p = np.sqrt(portfolio_variance_forecast(cov_forecast, weights))
    z_alpha = norm.ppf(alpha)
    return float(z_alpha * sigma_p)


# ---------------------------------------------------------------------------
# VaR economic / regulatory loss functions
# Convention: VaR is a positive magnitude, r_p is the realised portfolio return.
# Violation indicator: I_t = 1  iff  r_{p,t} < -VaR_t
# ---------------------------------------------------------------------------

def sarma_sts_loss(r_p: np.ndarray, var_forecast_series: np.ndarray) -> np.ndarray:
    """Sarma STS loss: (r_t + VaR_t)^2 on violations, 0 otherwise."""
    violations = r_p < -var_forecast_series
    return np.where(violations, (r_p + var_forecast_series) ** 2, 0.0)


def caporin_c1_loss(r_p: np.ndarray, var_forecast_series: np.ndarray) -> np.ndarray:
    """Caporin C1 loss: |1 - |r_t| / VaR_t| on violations, 0 otherwise."""
    violations = r_p < -var_forecast_series
    return np.where(
        violations,
        np.abs(1.0 - np.abs(r_p) / var_forecast_series),
        0.0,
    )


def caporin_c2_loss(r_p: np.ndarray, var_forecast_series: np.ndarray) -> np.ndarray:
    """Caporin C2 loss: (|r_t| - VaR_t)^2 / VaR_t on violations, 0 otherwise."""
    violations = r_p < -var_forecast_series
    return np.where(
        violations,
        (np.abs(r_p) - var_forecast_series) ** 2 / var_forecast_series,
        0.0,
    )


def caporin_c3_loss(r_p: np.ndarray, var_forecast_series: np.ndarray) -> np.ndarray:
    """Caporin C3 loss: |r_t + VaR_t| on violations, 0 otherwise."""
    violations = r_p < -var_forecast_series
    return np.where(violations, np.abs(r_p + var_forecast_series), 0.0)
