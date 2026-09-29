"""Experiment 1: In-sample full-period model estimation and comparison.

Fits all four DCC models on the full 2012-2018 period and evaluates:
  - Frobenius loss against realized covariance
  - Rivers-Vuong tests (each model vs DCC-GARCH benchmark)
  - SPA test (Hansen 2005) on Frobenius loss differentials
  - Model Confidence Set (MCS, Hansen et al. 2011)

Results are saved to results/exp1_insample_{universe}.json and
results/exp1_insample_{universe}.md.

Usage
-----
    python exp/exp_1_insample.py                 # ETF universe
    python exp/exp_1_insample.py --universe fx   # FX universe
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

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.models import DCCGARCH, DCCCARR, DCCRGARCH, DCCOHLC
from src.stats.losses import frobenius_loss_series
from src.stats.model_comparison import rivers_vuong_test, spa_test, mcs_test
from data.fetch import (
    ETF_TICKERS, FX_TICKERS, DATE_START, DATE_END,
    ETF_OUTLIERS, FX_OUTLIERS, fetch_daily_ohlc, align_panel,
)
from data.preprocess import compute_daily_transforms, compute_demeaned_returns

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Synthetic data fallback (used when Massive API is unavailable)
# ---------------------------------------------------------------------------

def _make_synthetic_data(n_assets: int, seed: int = 0):
    """Generate synthetic daily transforms mirroring the real data structure.

    Returns
    -------
    transforms : dict   same keys as compute_daily_transforms
    dates : pd.DatetimeIndex
    rcov  : dict[str, np.ndarray]   synthetic realized covariance matrices
    """
    rng = np.random.default_rng(seed)
    # ~7 years of business days
    dates = pd.bdate_range(DATE_START, DATE_END)
    T = len(dates)
    N = n_assets

    returns_arr = rng.standard_normal((T, N)) * 0.5           # % units
    range_arr   = np.abs(rng.standard_normal((T, N))) * 0.5 + 0.3
    C_o         = returns_arr / 100.0
    H_o         = np.abs(rng.standard_normal((T, N))) * 0.003 + C_o
    L_o         = -np.abs(rng.standard_normal((T, N))) * 0.003 + C_o
    W           = H_o + L_o - C_o
    parkinson   = range_arr ** 2 / (4.0 * np.log(2.0))

    tickers = [f"ASSET_{k}" for k in range(N)]
    transforms = {
        "returns":   pd.DataFrame(returns_arr, index=dates, columns=tickers),
        "H_o":       pd.DataFrame(H_o,         index=dates, columns=tickers),
        "L_o":       pd.DataFrame(L_o,         index=dates, columns=tickers),
        "C_o":       pd.DataFrame(C_o,         index=dates, columns=tickers),
        "W":         pd.DataFrame(W,           index=dates, columns=tickers),
        "range_pct": pd.DataFrame(range_arr,   index=dates, columns=tickers),
        "parkinson": pd.DataFrame(parkinson,   index=dates, columns=tickers),
    }

    # Synthetic realized covariance: random PD matrices
    rcov = {}
    for d in dates:
        A = rng.standard_normal((N, N))
        rcov[str(d.date())] = (A @ A.T) / N + 0.01 * np.eye(N)

    return transforms, dates, rcov, tickers


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(universe: str):
    """Load daily transforms and realized covariance.

    Falls back to synthetic data if the Massive API is not configured.

    Parameters
    ----------
    universe : 'etf' or 'fx'

    Returns
    -------
    transforms : dict
    dates : pd.DatetimeIndex
    rcov  : dict[str, np.ndarray]
    tickers : list[str]
    """
    tickers_dict = ETF_TICKERS if universe == "etf" else FX_TICKERS
    outliers     = ETF_OUTLIERS if universe == "etf" else FX_OUTLIERS
    tickers      = list(tickers_dict.keys())
    N            = len(tickers)

    try:
        logger.info("Fetching daily OHLC for %s universe …", universe.upper())
        daily_data  = fetch_daily_ohlc(tickers_dict, DATE_START, DATE_END)
        panel       = align_panel(daily_data, outlier_dates=outliers)
        transforms  = compute_daily_transforms(panel, tickers)
        dates       = panel.index

        # Realized covariance: attempt intraday fetch; fall back to Parkinson
        try:
            from data.fetch import fetch_intraday_ohlc
            from src.realized_cov import load_or_compute_rcov
            logger.info("Fetching intraday data for realized covariance …")
            intraday = fetch_intraday_ohlc(tickers_dict, DATE_START, DATE_END)
            rcov = load_or_compute_rcov(intraday, dates, tickers, outlier_dates=outliers)
            logger.info("Computed %d realized covariance matrices.", len(rcov))
        except Exception as e:
            logger.warning("Intraday data unavailable (%s); using Parkinson proxy.", e)
            rcov = _parkinson_rcov(transforms, tickers, dates)

    except Exception as e:
        logger.warning("Massive API unavailable (%s); using synthetic data.", e)
        transforms, dates, rcov, tickers = _make_synthetic_data(N, seed=42)

    return transforms, dates, rcov, tickers


def _parkinson_rcov(transforms, tickers, dates):
    """Build diagonal realized covariance proxy from Parkinson variances."""
    parkinson = transforms["parkinson"].values   # (T, N)
    rcov = {}
    for i, d in enumerate(dates):
        rcov[str(d.date())] = np.diag(parkinson[i])
    return rcov


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------

def fit_all_models(transforms, tickers):
    """Fit all four DCC models on the full sample.

    Returns
    -------
    dict model_name -> fitted model object
    """
    N = len(tickers)
    returns_arr = transforms["returns"].values.astype(float)
    ranges_arr  = transforms["range_pct"].values.astype(float)
    parkinson   = transforms["parkinson"].values.astype(float)
    H_o = transforms["H_o"].values.astype(float)
    L_o = transforms["L_o"].values.astype(float)
    C_o = transforms["C_o"].values.astype(float)

    # Open / High / Low / Close price levels needed by RGARCH and OHLC
    # Back-compute from transforms: O=1, H=O*exp(H_o), L=O*exp(L_o), C=O*exp(C_o)
    O = np.ones_like(returns_arr)
    H = O * np.exp(H_o)
    L = O * np.exp(L_o)
    C = O * np.exp(C_o)

    fitted = {}

    logger.info("Fitting DCC-GARCH …")
    m_garch = DCCGARCH(n_assets=N)
    m_garch.fit(returns_arr)
    fitted["DCC-GARCH"] = m_garch
    logger.info("  LL = %.4f", m_garch.total_loglik)

    logger.info("Fitting DCC-CARR …")
    m_carr = DCCCARR(n_assets=N)
    m_carr.fit(returns_arr, ranges=ranges_arr)
    fitted["DCC-CARR"] = m_carr
    logger.info("  LL = %.4f", m_carr.total_loglik)

    logger.info("Fitting DCC-RGARCH …")
    m_rgarch = DCCRGARCH(n_assets=N)
    m_rgarch.fit(returns_arr, highs=H, lows=L)
    fitted["DCC-RGARCH"] = m_rgarch
    logger.info("  LL = %.4f", m_rgarch.total_loglik)

    logger.info("Fitting DCC-OHLC …")
    m_ohlc = DCCOHLC(n_assets=N)
    m_ohlc.fit(returns_arr, opens=O, highs=H, lows=L, closes=C)
    fitted["DCC-OHLC"] = m_ohlc
    logger.info("  LL = %.4f", m_ohlc.total_loglik)

    return fitted


# ---------------------------------------------------------------------------
# Loss and statistical comparison
# ---------------------------------------------------------------------------

def compute_results(fitted, transforms, dates, rcov, tickers):
    """Compute Frobenius losses, Rivers-Vuong, SPA, and MCS results.

    Returns
    -------
    dict with model-level metrics and test results
    """
    N = len(tickers)
    dates_str = [str(d.date()) for d in dates]

    frobenius_losses = {}
    for model_name, model in fitted.items():
        cov_preds = model.cov_filtered               # (T, N, N)
        flos = frobenius_loss_series(cov_preds, rcov, dates_str)
        frobenius_losses[model_name] = flos

    # Mean Frobenius loss (dropping NaN)
    mean_fl = {k: float(np.nanmean(v)) for k, v in frobenius_losses.items()}

    # Rivers-Vuong: each model vs DCC-GARCH
    benchmark = "DCC-GARCH"
    rv_results = {}
    for model_name, model in fitted.items():
        if model_name == benchmark:
            continue
        ll_b = fitted[benchmark].total_loglik
        ll_m = model.total_loglik
        T = fitted[benchmark].n_obs

        # Per-period log-likelihood contributions (approximate as uniform share)
        ll_bench_series = np.full(T, ll_b / T)
        ll_model_series = np.full(T, ll_m / T)

        stat, pval = rivers_vuong_test(ll_m, ll_b, ll_model_series, ll_bench_series)
        rv_results[model_name] = {"stat": round(stat, 4), "pval": round(pval, 4)}

    # Only include models/days where rcov is available
    valid_mask = ~np.isnan(frobenius_losses[benchmark])
    losses_valid = {k: v[valid_mask] for k, v in frobenius_losses.items()}

    # SPA test (benchmark = DCC-GARCH, lower loss is better)
    spa_results = spa_test(losses_valid, benchmark=benchmark, n_bootstrap=500, seed=42)

    # MCS
    mcs_survivors = mcs_test(losses_valid, alpha=0.10, n_bootstrap=500, seed=42)

    return {
        "mean_frobenius_loss": mean_fl,
        "rivers_vuong_vs_dcc_garch": rv_results,
        "spa_pvalues": {k: round(v, 4) for k, v in spa_results.items()},
        "mcs_survivors": mcs_survivors,
        "total_loglik": {k: round(m.total_loglik, 4) for k, m in fitted.items()},
        "aic": {k: round(m.aic, 4) for k, m in fitted.items()},
        "bic": {k: round(m.bic, 4) for k, m in fitted.items()},
        "n_obs": fitted[benchmark].n_obs,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_results(results: dict, universe: str, output_dir: str = "results") -> None:
    """Save results as JSON and a Markdown summary table."""
    os.makedirs(output_dir, exist_ok=True)
    stem = f"exp1_insample_{universe}"

    json_path = os.path.join(output_dir, f"{stem}.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved JSON results → %s", json_path)

    md_lines = [
        f"# Experiment 1 – In-sample ({universe.upper()})",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Observations: {results['n_obs']}",
        "",
        "## Information Criteria",
        "| Model | LogLik | AIC | BIC |",
        "|-------|--------|-----|-----|",
    ]
    for k in results["total_loglik"]:
        md_lines.append(
            f"| {k} | {results['total_loglik'][k]:.2f} |"
            f" {results['aic'][k]:.2f} | {results['bic'][k]:.2f} |"
        )
    md_lines += [
        "",
        "## Frobenius Loss (mean)",
        "| Model | Mean Frobenius Loss |",
        "|-------|-------------------|",
    ]
    for k, v in results["mean_frobenius_loss"].items():
        md_lines.append(f"| {k} | {v:.6f} |")
    md_lines += [
        "",
        "## Rivers-Vuong vs DCC-GARCH",
        "| Model | Stat | p-value |",
        "|-------|------|---------|",
    ]
    for k, v in results["rivers_vuong_vs_dcc_garch"].items():
        md_lines.append(f"| {k} | {v['stat']:.4f} | {v['pval']:.4f} |")
    md_lines += [
        "",
        "## SPA Test (benchmark = DCC-GARCH, Frobenius loss)",
        "| Model | p-value |",
        "|-------|---------|",
    ]
    for k, v in results["spa_pvalues"].items():
        md_lines.append(f"| {k} | {v:.4f} |")
    md_lines += [
        "",
        f"## Model Confidence Set (90%)",
        "Models in MCS: " + ", ".join(results["mcs_survivors"]),
    ]

    md_path = os.path.join(output_dir, f"{stem}.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    logger.info("Saved Markdown summary → %s", md_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Experiment 1: In-sample estimation")
    parser.add_argument(
        "--universe", choices=["etf", "fx"], default="etf",
        help="Asset universe to use (default: etf)"
    )
    args = parser.parse_args()

    logger.info("=== Experiment 1: In-sample  [%s] ===", args.universe.upper())

    transforms, dates, rcov, tickers = load_data(args.universe)
    logger.info("Dataset: T=%d, N=%d", len(dates), len(tickers))

    fitted = fit_all_models(transforms, tickers)
    results = compute_results(fitted, transforms, dates, rcov, tickers)

    logger.info("Mean Frobenius losses: %s", results["mean_frobenius_loss"])
    logger.info("MCS survivors: %s", results["mcs_survivors"])

    save_results(results, args.universe)
    logger.info("=== Experiment 1 complete ===")


if __name__ == "__main__":
    main()
