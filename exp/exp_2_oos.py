"""Experiment 2: Out-of-sample rolling-window covariance forecasts.

For each model, estimates on a fixed-width window ending at t-1 and produces
the one-day-ahead covariance forecast H_{t|t-1}.

Rolling scheme
--------------
  Training window : 2012-01-03 – 2015-12-31   (≈ 1008 business days)
  Forecast period : 2016-01-04 – 2018-12-31   (≈ 754 business days)
  Window width    : fixed (no expansion)

Evaluation
----------
  - Per-day Frobenius loss against realized covariance
  - SPA test (benchmark = DCC-GARCH)
  - MCS (90 % confidence level)

Usage
-----
    python exp/exp_2_oos.py                 # ETF universe
    python exp/exp_2_oos.py --universe fx   # FX universe
"""
import argparse
import json
import logging
import os
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.models import DCCGARCH, DCCCARR, DCCRGARCH, DCCOHLC
from src.stats.losses import frobenius_loss_series
from src.stats.model_comparison import spa_test, mcs_test
from data.fetch import (
    ETF_TICKERS, FX_TICKERS, DATE_START, DATE_END,
    ETF_OUTLIERS, FX_OUTLIERS, fetch_daily_ohlc, align_panel,
)
from data.preprocess import compute_daily_transforms, compute_demeaned_returns
from exp.exp_1_insample import load_data, _parkinson_rcov   # reuse helpers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

TRAIN_END   = "2015-12-31"
FCST_START  = "2016-01-04"


# ---------------------------------------------------------------------------
# Rolling OOS loop
# ---------------------------------------------------------------------------

def rolling_oos_forecasts(transforms, dates, tickers, refit_freq: int = 1):
    """Run the fixed-width rolling window and collect one-step-ahead forecasts.

    Parameters
    ----------
    transforms : dict   output of compute_daily_transforms
    dates : pd.DatetimeIndex
    tickers : list[str]
    refit_freq : int
        Re-estimate model parameters every this many OOS steps (default 1 =
        daily).  For refit_freq > 1, parameters are held fixed between refits
        and forecast_one_step is called with the cached model on the current
        window, which greatly reduces runtime without discarding all information.

    Returns
    -------
    dict model_name -> np.ndarray of shape (T_oos, N, N) forecast covariances
    forecast_dates : list[str]   OOS dates in YYYY-MM-DD format
    """
    N = len(tickers)
    returns_arr = transforms["returns"].values.astype(float)
    ranges_arr  = transforms["range_pct"].values.astype(float)
    H_o = transforms["H_o"].values.astype(float)
    L_o = transforms["L_o"].values.astype(float)
    C_o = transforms["C_o"].values.astype(float)

    # Back-compute OHLC levels from log ratios
    O = np.ones_like(returns_arr)
    H_arr = O * np.exp(H_o)
    L_arr = O * np.exp(L_o)
    C_arr = O * np.exp(C_o)

    # Identify training-end and forecast start indices
    train_end_dt = pd.Timestamp(TRAIN_END)
    train_idx    = np.searchsorted(dates, train_end_dt, side="right")
    if train_idx >= len(dates):
        raise ValueError(f"TRAIN_END {TRAIN_END} is after all available dates.")

    logger.info(
        "Rolling OOS: training window size = %d, forecast horizon = %d days, refit_freq=%d",
        train_idx, len(dates) - train_idx, refit_freq,
    )

    model_names = ["DCC-GARCH", "DCC-CARR", "DCC-RGARCH", "DCC-OHLC"]
    forecasts   = {k: [] for k in model_names}
    forecast_dates = []

    # Cached fitted models between refits
    cached: dict = {k: None for k in model_names}

    for step, t in enumerate(tqdm(range(train_idx, len(dates)), desc="OOS loop", unit="day")):
        # Window: fixed width = train_idx rows
        win_start = t - train_idx
        win_end   = t           # exclusive: rows [win_start, win_end)

        r_w  = returns_arr[win_start:win_end]
        rg_w = ranges_arr[win_start:win_end]
        O_w  = O[win_start:win_end]
        H_w  = H_arr[win_start:win_end]
        L_w  = L_arr[win_start:win_end]
        C_w  = C_arr[win_start:win_end]

        date_t = str(dates[t].date())
        forecast_dates.append(date_t)
        do_refit = (step % refit_freq == 0)

        # DCC-GARCH
        try:
            if do_refit or cached["DCC-GARCH"] is None:
                m = DCCGARCH(n_assets=N)
                m.fit(r_w)
                cached["DCC-GARCH"] = m
            else:
                m = cached["DCC-GARCH"]
            H_fc = m.forecast_one_step(r_w)
        except Exception as e:
            logger.debug("DCC-GARCH failed at %s: %s", date_t, e)
            H_fc = np.eye(N)
            cached["DCC-GARCH"] = None
        forecasts["DCC-GARCH"].append(H_fc)

        # DCC-CARR
        try:
            if do_refit or cached["DCC-CARR"] is None:
                m = DCCCARR(n_assets=N)
                m.fit(r_w, ranges=rg_w)
                cached["DCC-CARR"] = m
            else:
                m = cached["DCC-CARR"]
            H_fc = m.forecast_one_step(r_w, ranges=rg_w)
        except Exception as e:
            logger.debug("DCC-CARR failed at %s: %s", date_t, e)
            H_fc = np.eye(N)
            cached["DCC-CARR"] = None
        forecasts["DCC-CARR"].append(H_fc)

        # DCC-RGARCH
        try:
            if do_refit or cached["DCC-RGARCH"] is None:
                m = DCCRGARCH(n_assets=N)
                m.fit(r_w, highs=H_w, lows=L_w)
                cached["DCC-RGARCH"] = m
            else:
                m = cached["DCC-RGARCH"]
            H_fc = m.forecast_one_step(r_w, highs=H_w, lows=L_w)
        except Exception as e:
            logger.debug("DCC-RGARCH failed at %s: %s", date_t, e)
            H_fc = np.eye(N)
            cached["DCC-RGARCH"] = None
        forecasts["DCC-RGARCH"].append(H_fc)

        # DCC-OHLC
        try:
            if do_refit or cached["DCC-OHLC"] is None:
                m = DCCOHLC(n_assets=N)
                m.fit(r_w, opens=O_w, highs=H_w, lows=L_w, closes=C_w)
                cached["DCC-OHLC"] = m
            else:
                m = cached["DCC-OHLC"]
            H_fc = m.forecast_one_step(r_w, opens=O_w, highs=H_w, lows=L_w, closes=C_w)
        except Exception as e:
            logger.debug("DCC-OHLC failed at %s: %s", date_t, e)
            H_fc = np.eye(N)
            cached["DCC-OHLC"] = None
        forecasts["DCC-OHLC"].append(H_fc)

    # Stack into arrays
    for k in model_names:
        forecasts[k] = np.stack(forecasts[k])   # (T_oos, N, N)

    return forecasts, forecast_dates


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_oos(forecasts, rcov, forecast_dates):
    """Compute Frobenius losses, SPA, and MCS for OOS forecasts.

    Returns
    -------
    dict of results
    """
    fl = {}
    for model_name, cov_preds in forecasts.items():
        flos = frobenius_loss_series(cov_preds, rcov, forecast_dates)
        fl[model_name] = flos

    mean_fl = {k: float(np.nanmean(v)) for k, v in fl.items()}

    # Valid observations (rcov available)
    valid_mask = ~np.isnan(fl["DCC-GARCH"])
    losses_valid = {k: v[valid_mask] for k, v in fl.items()}

    spa   = spa_test(losses_valid, benchmark="DCC-GARCH", n_bootstrap=500, seed=42)
    mcs   = mcs_test(losses_valid, alpha=0.10, n_bootstrap=500, seed=42)

    return {
        "mean_frobenius_loss": mean_fl,
        "spa_pvalues": {k: round(v, 4) for k, v in spa.items()},
        "mcs_survivors": mcs,
        "n_oos": int(valid_mask.sum()),
        "forecast_start": forecast_dates[0] if forecast_dates else "N/A",
        "forecast_end":   forecast_dates[-1] if forecast_dates else "N/A",
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_forecasts_cache(
    forecasts: dict, forecast_dates: list, universe: str,
    output_dir: str = "results",
) -> str:
    """Persist OOS forecast arrays so exp_3 can reuse them without re-running.

    Returns the path to the saved .npz file.
    """
    os.makedirs(output_dir, exist_ok=True)
    cache_path = os.path.join(output_dir, f"exp2_forecasts_{universe}.npz")
    np.savez_compressed(
        cache_path,
        forecast_dates=np.array(forecast_dates, dtype="U10"),
        **{k.replace("-", "_"): v for k, v in forecasts.items()},
    )
    logger.info("Saved forecast cache → %s", cache_path)
    return cache_path


def load_forecasts_cache(universe: str, output_dir: str = "results"):
    """Load previously cached OOS forecasts.  Returns (forecasts, forecast_dates) or None."""
    cache_path = os.path.join(output_dir, f"exp2_forecasts_{universe}.npz")
    if not os.path.exists(cache_path):
        return None, None
    data = np.load(cache_path, allow_pickle=False)
    forecast_dates = list(data["forecast_dates"])
    model_key_map = {
        "DCC_GARCH": "DCC-GARCH",
        "DCC_CARR":  "DCC-CARR",
        "DCC_RGARCH": "DCC-RGARCH",
        "DCC_OHLC":  "DCC-OHLC",
    }
    forecasts = {v: data[k] for k, v in model_key_map.items() if k in data}
    logger.info("Loaded forecast cache ← %s  (%d dates)", cache_path, len(forecast_dates))
    return forecasts, forecast_dates


def save_results(results: dict, universe: str, output_dir: str = "results") -> None:
    """Save OOS results as JSON and Markdown."""
    os.makedirs(output_dir, exist_ok=True)
    stem = f"exp2_oos_{universe}"

    json_path = os.path.join(output_dir, f"{stem}.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved JSON → %s", json_path)

    lines = [
        f"# Experiment 2 – Out-of-sample OOS ({universe.upper()})",
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"OOS period: {results['forecast_start']} – {results['forecast_end']}",
        f"OOS obs.  : {results['n_oos']}",
        "",
        "## Mean Frobenius Loss",
        "| Model | Mean Frobenius Loss |",
        "|-------|-------------------|",
    ]
    for k, v in results["mean_frobenius_loss"].items():
        lines.append(f"| {k} | {v:.6f} |")
    lines += [
        "",
        "## SPA Test (benchmark = DCC-GARCH)",
        "| Model | p-value |",
        "|-------|---------|",
    ]
    for k, v in results["spa_pvalues"].items():
        lines.append(f"| {k} | {v:.4f} |")
    lines += [
        "",
        "## Model Confidence Set (90 %)",
        "Survivors: " + ", ".join(results["mcs_survivors"]),
    ]

    md_path = os.path.join(output_dir, f"{stem}.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info("Saved Markdown → %s", md_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Experiment 2: OOS forecasts")
    parser.add_argument("--universe", choices=["etf", "fx"], default="etf")
    parser.add_argument(
        "--refit-freq", type=int, default=1,
        help="Re-estimate parameters every N OOS steps (default 1 = daily). "
             "Larger values reduce runtime; parameters are cached between refits.",
    )
    args = parser.parse_args()

    logger.info("=== Experiment 2: OOS  [%s] ===", args.universe.upper())

    transforms, dates, rcov, tickers = load_data(args.universe)
    logger.info("Full dataset: T=%d, N=%d", len(dates), len(tickers))

    forecasts, forecast_dates = rolling_oos_forecasts(
        transforms, dates, tickers, refit_freq=args.refit_freq
    )
    # Persist forecasts so exp_3 can load them without re-running the OOS loop
    save_forecasts_cache(forecasts, forecast_dates, args.universe)
    results = evaluate_oos(forecasts, rcov, forecast_dates)

    logger.info("Mean Frobenius losses: %s", results["mean_frobenius_loss"])
    logger.info("MCS survivors: %s", results["mcs_survivors"])

    save_results(results, args.universe)
    logger.info("=== Experiment 2 complete ===")


if __name__ == "__main__":
    main()
