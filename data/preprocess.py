import numpy as np
import pandas as pd
from typing import Dict, Tuple


def compute_daily_transforms(panel: pd.DataFrame, tickers: list) -> Dict[str, pd.DataFrame]:
    """Compute all daily OHLC transforms needed for DCC model estimation.

    Paper definitions
    -----------------
    r_kt      = 100 * ln(C_kt / O_kt)          open-to-close return
    H^o_kt    = ln(H_kt / O_kt)                 high / open log ratio
    L^o_kt    = ln(L_kt / O_kt)                 low  / open log ratio
    C^o_kt    = ln(C_kt / O_kt)                 close / open log ratio
    W_kt      = H^o_kt + L^o_kt - C^o_kt        Popov balanced excess return
    R_kt      = 100 * ln(H_kt / L_kt)           daily log range (percent)
    sigma2_P  = R_kt^2 / (4 * ln 2)             Parkinson variance proxy

    Parameters
    ----------
    panel : pd.DataFrame
        MultiIndex columns (ticker, ohlc_field) as returned by ``align_panel``.
    tickers : list of str
        Ordered list of ticker symbols present in *panel*.

    Returns
    -------
    dict with keys:
        'returns'   – open-to-close returns (T × N)
        'H_o'       – log(H / O)             (T × N)
        'L_o'       – log(L / O)             (T × N)
        'C_o'       – log(C / O)             (T × N)
        'W'         – Popov balanced excess   (T × N)
        'range_pct' – 100 * log(H / L)       (T × N)
        'parkinson' – Parkinson variance      (T × N)
    Each value is a pd.DataFrame indexed by date with columns = tickers.
    """
    keys = ['returns', 'H_o', 'L_o', 'C_o', 'W', 'range_pct', 'parkinson']
    out = {k: pd.DataFrame(index=panel.index, columns=tickers, dtype=float)
           for k in keys}

    for t in tickers:
        O = panel[(t, 'open')].values.astype(float)
        H = panel[(t, 'high')].values.astype(float)
        L = panel[(t, 'low')].values.astype(float)
        C = panel[(t, 'close')].values.astype(float)

        H_o = np.log(H / O)
        L_o = np.log(L / O)
        C_o = np.log(C / O)
        R   = 100.0 * np.log(H / L)

        out['returns'][t]   = 100.0 * C_o
        out['H_o'][t]       = H_o
        out['L_o'][t]       = L_o
        out['C_o'][t]       = C_o
        out['W'][t]         = H_o + L_o - C_o
        out['range_pct'][t] = R
        out['parkinson'][t] = R**2 / (4.0 * np.log(2.0))

    return out


def compute_demeaned_returns(returns: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Demean open-to-close returns using a constant-only mean equation.

    epsilon_kt = r_kt - gamma_k0,  where gamma_k0 = sample mean of r_kt

    Parameters
    ----------
    returns : pd.DataFrame, shape (T, N)
        Open-to-close log returns.

    Returns
    -------
    epsilon : pd.DataFrame, shape (T, N)
        Demeaned residuals.
    means : pd.Series, length N
        Estimated per-asset means (gamma_k0).
    """
    means   = returns.mean(axis=0)
    epsilon = returns - means
    return epsilon, means


def validate_ohlc(panel: pd.DataFrame, tickers: list) -> None:
    """Assert fundamental OHLC validity: L <= {O, C} <= H for every row.

    Parameters
    ----------
    panel : pd.DataFrame with MultiIndex columns (ticker, field)
    tickers : list of ticker strings

    Raises
    ------
    AssertionError if any bar violates the OHLC constraint.
    """
    for t in tickers:
        O = panel[(t, 'open')]
        H = panel[(t, 'high')]
        L = panel[(t, 'low')]
        C = panel[(t, 'close')]

        assert (H >= O).all(), f'High < Open for {t}'
        assert (H >= C).all(), f'High < Close for {t}'
        assert (L <= O).all(), f'Low > Open for {t}'
        assert (L <= C).all(), f'Low > Close for {t}'
