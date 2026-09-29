"""OHLC data transformations for DCC-family models.

All price-based inputs are assumed to be in levels (not logs).
"""
import numpy as np
import pandas as pd
from typing import Union

ArrayLike = Union[np.ndarray, pd.DataFrame]


# ---------------------------------------------------------------------------
# Basic transforms
# ---------------------------------------------------------------------------

def log_returns(close: np.ndarray) -> np.ndarray:
    """Compute daily log returns from close prices.

    Parameters
    ----------
    close : (T,) or (T, N) array of closing prices

    Returns
    -------
    (T-1,) or (T-1, N) array of log returns
    """
    return np.diff(np.log(close), axis=0)


def ohlc_range(ohlc: np.ndarray) -> np.ndarray:
    """Compute log range: log(H_t) - log(L_t).

    Parameters
    ----------
    ohlc : (T, 4) array with columns [Open, High, Low, Close]

    Returns
    -------
    (T,) non-negative range array
    """
    H = ohlc[:, 1]
    L = ohlc[:, 2]
    return np.log(H) - np.log(L)


def parkinson_variance(ohlc: np.ndarray) -> np.ndarray:
    """Parkinson (1980) variance estimator: (log H/L)^2 / (4 ln 2).

    Parameters
    ----------
    ohlc : (T, 4) array with columns [Open, High, Low, Close]

    Returns
    -------
    (T,) non-negative variance estimate array
    """
    r = ohlc_range(ohlc)
    return r ** 2 / (4.0 * np.log(2.0))


def garman_klass_variance(ohlc: np.ndarray) -> np.ndarray:
    """Garman-Klass (1980) variance estimator.

    sigma^2_GK = 0.5*(log H/L)^2 - (2*ln2 - 1)*(log C/O)^2

    Parameters
    ----------
    ohlc : (T, 4) array with columns [Open, High, Low, Close]

    Returns
    -------
    (T,) non-negative variance estimate array
    """
    O, H, L, C = ohlc[:, 0], ohlc[:, 1], ohlc[:, 2], ohlc[:, 3]
    u = np.log(H / O)
    d = np.log(L / O)
    c = np.log(C / O)
    gk = 0.5 * (u - d) ** 2 - (2.0 * np.log(2.0) - 1.0) * c ** 2
    return np.maximum(gk, 0.0)


def compute_W_kt(ohlc: np.ndarray) -> np.ndarray:
    """Compute W_kt = H_o + L_o - C_o (open-normalised log-price sum).

    Where H_o = log(H/O), L_o = log(L/O), C_o = log(C/O).

    Parameters
    ----------
    ohlc : (T, 4) array with columns [Open, High, Low, Close]

    Returns
    -------
    (T,) array of W_kt values
    """
    O, H, L, C = ohlc[:, 0], ohlc[:, 1], ohlc[:, 2], ohlc[:, 3]
    H_o = np.log(H / O)
    L_o = np.log(L / O)
    C_o = np.log(C / O)
    return H_o + L_o - C_o


def rogers_satchell_variance(ohlc: np.ndarray) -> np.ndarray:
    """Rogers-Satchell (1991) variance estimator.

    sigma^2_RS = u(u-c) + d(d-c)
    where u = log(H/O), d = log(L/O), c = log(C/O).

    Parameters
    ----------
    ohlc : (T, 4) array with columns [Open, High, Low, Close]

    Returns
    -------
    (T,) non-negative variance estimate array
    """
    O, H, L, C = ohlc[:, 0], ohlc[:, 1], ohlc[:, 2], ohlc[:, 3]
    u = np.log(H / O)
    d = np.log(L / O)
    c = np.log(C / O)
    rs = u * (u - c) + d * (d - c)
    return np.maximum(rs, 0.0)


# ---------------------------------------------------------------------------
# Validity
# ---------------------------------------------------------------------------

def ohlc_is_valid(ohlc: np.ndarray) -> np.ndarray:
    """Check OHLC validity: H >= max(O,C) and L <= min(O,C).

    Parameters
    ----------
    ohlc : (T, 4) array [Open, High, Low, Close]

    Returns
    -------
    (T,) boolean array, True where row passes all checks
    """
    O, H, L, C = ohlc[:, 0], ohlc[:, 1], ohlc[:, 2], ohlc[:, 3]
    return (
        (H >= O)
        & (H >= C)
        & (L <= O)
        & (L <= C)
        & (H >= L)
        & np.all(ohlc > 0, axis=1)
    )
