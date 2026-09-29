import os
import logging
import pandas as pd
import numpy as np
from massive import RESTClient

logger = logging.getLogger(__name__)

# ETF universe tickers
ETF_TICKERS = {
    'SPYG': 'SPDR Portfolio SP500 Growth',
    'AGG': 'iShares Core US Aggregate Bond',
    'IYR': 'iShares US Real Estate',
    'USO': 'United States Oil Fund',
    'GLD': 'SPDR Gold Shares'
}

# FX tickers (using available FX pairs from Massive)
FX_TICKERS = {
    'C:EURUSD': 'EURUSD',
    'C:USDJPY': 'USDJPY',
    'C:GBPUSD': 'GBPUSD',
    'C:AUDUSD': 'AUDUSD',
    'C:USDCAD': 'USDCAD'
}

DATE_START = '2012-01-03'
DATE_END = '2018-12-31'

ETF_OUTLIERS = ['2015-08-24']
FX_OUTLIERS = ['2016-06-23', '2016-10-07']


def get_client() -> RESTClient:
    api_key = os.getenv('MASSIVE_API_KEY') or os.getenv('MASSIVE_TOKEN')
    if not api_key:
        raise ValueError('MASSIVE_API_KEY environment variable not set')
    return RESTClient(api_key=api_key)


def fetch_daily_ohlc(tickers: dict, date_start: str, date_end: str) -> dict:
    """Fetch daily OHLC bars for a set of tickers.

    Parameters
    ----------
    tickers : dict mapping ticker -> description
    date_start : str, e.g. '2012-01-03'
    date_end : str, e.g. '2018-12-31'

    Returns
    -------
    dict mapping ticker -> pd.DataFrame with columns (open, high, low, close, volume)
    and a DatetimeIndex named 'date'.
    """
    client = get_client()
    all_data = {}

    for ticker in tickers:
        logger.info(f'Fetching daily OHLC for {ticker}')
        aggs = []
        try:
            for a in client.list_aggs(
                ticker=ticker,
                multiplier=1,
                timespan='day',
                from_=date_start,
                to=date_end,
                limit=50000,
                adjusted=True
            ):
                aggs.append(a)
        except Exception as e:
            logger.error(f'Failed to fetch {ticker}: {e}')
            continue

        if not aggs:
            logger.warning(f'No data returned for {ticker}')
            continue

        df = pd.DataFrame([{
            'date': pd.Timestamp(a.timestamp, unit='ms', tz='UTC').normalize(),
            'open': a.open,
            'high': a.high,
            'low': a.low,
            'close': a.close,
            'volume': a.volume
        } for a in aggs])
        df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None).dt.normalize()
        df = df.set_index('date').sort_index()
        df = df[~df.index.duplicated(keep='last')]
        all_data[ticker] = df

    return all_data


def fetch_intraday_ohlc(tickers: dict, date_start: str, date_end: str, multiplier: int = 5) -> dict:
    """Fetch intraday OHLC bars (default 5-minute) for realized covariance computation.

    Parameters
    ----------
    tickers : dict mapping ticker -> description
    date_start : str, e.g. '2012-01-03'
    date_end : str, e.g. '2018-12-31'
    multiplier : int, bar size in minutes

    Returns
    -------
    dict mapping ticker -> pd.DataFrame with columns (open, high, low, close, volume)
    and a DatetimeIndex named 'timestamp'.
    """
    client = get_client()
    all_data = {}

    for ticker in tickers:
        logger.info(f'Fetching {multiplier}min intraday for {ticker}')
        aggs = []
        try:
            for a in client.list_aggs(
                ticker=ticker,
                multiplier=multiplier,
                timespan='minute',
                from_=date_start,
                to=date_end,
                limit=50000,
                adjusted=True
            ):
                aggs.append(a)
        except Exception as e:
            logger.error(f'Failed to fetch intraday {ticker}: {e}')
            continue

        if not aggs:
            logger.warning(f'No intraday data for {ticker}')
            continue

        df = pd.DataFrame([{
            'timestamp': pd.Timestamp(a.timestamp, unit='ms', tz='UTC'),
            'open': a.open,
            'high': a.high,
            'low': a.low,
            'close': a.close,
            'volume': a.volume
        } for a in aggs])
        df['timestamp'] = pd.to_datetime(df['timestamp']).dt.tz_localize(None)
        df = df.set_index('timestamp').sort_index()
        df = df[~df.index.duplicated(keep='last')]
        all_data[ticker] = df

    return all_data


def align_panel(data_dict: dict, outlier_dates: list = None) -> pd.DataFrame:
    """Align multiple ticker DataFrames on common dates and remove outlier dates.

    Parameters
    ----------
    data_dict : dict mapping ticker -> pd.DataFrame (daily OHLC)
    outlier_dates : list of date strings to drop (e.g. ['2015-08-24'])

    Returns
    -------
    pd.DataFrame with a DatetimeIndex and MultiIndex columns (ticker, field).
    Only rows where every ticker has a non-null close price are retained.
    """
    panel = pd.concat(data_dict, axis=1)

    # Retain only dates where all tickers have a close price
    close_cols = [(t, 'close') for t in data_dict]
    panel = panel.dropna(subset=close_cols)

    if outlier_dates:
        outlier_idx = pd.to_datetime(outlier_dates)
        panel = panel[~panel.index.isin(outlier_idx)]

    return panel
