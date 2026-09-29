import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


def compute_intraday_returns(
    intraday_data: Dict[str, pd.DataFrame],
    session_start: str = '09:30',
    session_end: str = '16:00',
) -> Dict[str, pd.DataFrame]:
    """Compute intraday log returns from bar close prices within the daily session.

    The overnight gap is excluded by dropping the first bar of each trading day,
    whose log return would span the previous close to the opening bar.

    For every subsequent bar within [session_start, session_end]:
        r_{t,m} = ln(close_{t,m} / close_{t,m-1})

    Parameters
    ----------
    intraday_data : dict
        Mapping ticker -> pd.DataFrame with a DatetimeIndex and a 'close' column.
    session_start : str
        Session open time, e.g. '09:30'.  Inclusive.
    session_end : str
        Session close time, e.g. '16:00'.  Inclusive.

    Returns
    -------
    dict mapping ticker -> pd.DataFrame with columns ['log_ret', 'date'],
    indexed by the intraday timestamp.  The first bar of each day is absent.
    """
    start_t = pd.Timestamp(f'2000-01-01 {session_start}').time()
    end_t   = pd.Timestamp(f'2000-01-01 {session_end}').time()

    intraday_returns: Dict[str, pd.DataFrame] = {}

    for ticker, df in intraday_data.items():
        t_arr = df.index.time
        df_session = df[(t_arr >= start_t) & (t_arr <= end_t)].copy()

        df_session['log_ret'] = np.log(
            df_session['close'] / df_session['close'].shift(1)
        )
        df_session['date'] = df_session.index.normalize()

        # Drop the first intraday bar of every calendar day (overnight jump)
        first_bar_mask = df_session.groupby('date').cumcount() == 0
        df_session = df_session[~first_bar_mask].dropna(subset=['log_ret'])

        intraday_returns[ticker] = df_session[['log_ret', 'date']]

    return intraday_returns


def compute_realized_covariance(
    intraday_returns: Dict[str, pd.DataFrame],
    common_dates: pd.Index,
    tickers: List[str],
    outlier_dates: Optional[List[str]] = None,
) -> Dict[str, np.ndarray]:
    """Compute realized covariance matrices from synchronized intraday returns.

    For each trading day *t*:

        RC_t = sum_{m=1}^{M_t} r_{t,m} r_{t,m}'

    where r_{t,m} is the N-vector of simultaneous intraday returns at bar *m*,
    and the sum runs over the M_t bars present in *all* tickers (synchronization).

    Parameters
    ----------
    intraday_returns : dict
        Mapping ticker -> pd.DataFrame with columns ['log_ret', 'date'], as
        returned by :func:`compute_intraday_returns`.
    common_dates : pd.Index
        Dates for which RC matrices are requested.
    tickers : list of str
        Asset ordering that determines the row/column layout of each RC matrix.
    outlier_dates : list of str, optional
        Dates to skip entirely (e.g. flash-crash days).

    Returns
    -------
    dict mapping date string (YYYY-MM-DD) -> (N × N) ndarray.
    Days with fewer than 2 synchronized bars, or missing data for any ticker,
    are silently omitted and a warning is logged.
    """
    outlier_set: set = set()
    if outlier_dates:
        outlier_set = {pd.Timestamp(d).date() for d in outlier_dates}

    n = len(tickers)
    rcov_dict: Dict[str, np.ndarray] = {}

    for date in common_dates:
        date_val = pd.Timestamp(date).date()
        if date_val in outlier_set:
            continue

        # Gather per-ticker returns for this date
        ret_by_ticker: Dict[str, pd.Series] = {}
        for ticker in tickers:
            df_t = intraday_returns.get(ticker)
            if df_t is None:
                break
            mask = df_t['date'] == pd.Timestamp(date_val)
            ret_by_ticker[ticker] = df_t.loc[mask, 'log_ret']

        if len(ret_by_ticker) < n:
            logger.warning(f'Missing intraday data for {n - len(ret_by_ticker)} ticker(s) on {date_val}')
            continue

        # Synchronize: keep only timestamps present in every ticker
        idx_sets = [set(ret_by_ticker[t].index) for t in tickers]
        common_idx = sorted(set.intersection(*idx_sets))

        if len(common_idx) < 2:
            logger.warning(
                f'Insufficient synchronized bars on {date_val}: {len(common_idx)} bar(s)'
            )
            continue

        # Build (M × N) return matrix and sum outer products
        R_mat = np.column_stack([
            ret_by_ticker[t].reindex(common_idx).values for t in tickers
        ])  # shape (M, N)

        rcov = R_mat.T @ R_mat                  # (N, N)
        rcov = (rcov + rcov.T) / 2.0            # enforce exact symmetry

        rcov_dict[str(date_val)] = rcov

    return rcov_dict


def load_or_compute_rcov(
    intraday_data: Dict[str, pd.DataFrame],
    common_dates: pd.Index,
    tickers: List[str],
    session_start: str = '09:30',
    session_end: str = '16:00',
    outlier_dates: Optional[List[str]] = None,
) -> Dict[str, np.ndarray]:
    """Convenience wrapper: compute intraday returns then realized covariances.

    Parameters
    ----------
    intraday_data : dict
        Raw minute-bar DataFrames keyed by ticker, as returned by
        :func:`data.fetch.fetch_intraday_ohlc`.
    common_dates : pd.Index
        Trading days to include.
    tickers : list of str
        Asset ordering.
    session_start : str
        Intraday session open, e.g. '09:30'.
    session_end : str
        Intraday session close, e.g. '16:00'.
    outlier_dates : list of str, optional
        Dates to exclude from RC computation.

    Returns
    -------
    dict mapping YYYY-MM-DD -> (N × N) realized covariance ndarray.
    """
    intraday_returns = compute_intraday_returns(intraday_data, session_start, session_end)
    return compute_realized_covariance(intraday_returns, common_dates, tickers, outlier_dates)
