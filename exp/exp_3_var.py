"""Experiment 3: VaR portfolio backtesting and economic loss comparison.

Uses the same rolling-window OOS forecasts as Experiment 2 to construct
portfolio VaR forecasts, then runs VaR backtests and economic loss comparisons.

Portfolio
---------
  Equal-weighted: w_k = 1/N  for all k

VaR levels
----------
  Primary : 95 % (alpha = 0.05, i.e. lower 5% tail)
  Optional: 99 % (alpha = 0.01)

Backtest suite
--------------
  - Kupiec (1995) unconditional coverage
  - Christoffersen (1998) independence and conditional coverage
  - Candelon et al. (2011) GMM duration-based test

Economic losses
---------------
  - Sarma STS  (violation size)
  - Caporin C1 (relative overshoot)
  - Caporin C2 (squared overshoot / VaR)
  - Caporin C3 (absolute overshoot)

  SPA test and MCS applied to each loss function.

Usage
-----
    python exp/exp_3_var.py                 # ETF, 95 % VaR
    python exp/exp_3_var.py --universe fx --alpha 0.01
"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.stats.losses import (
    var_forecast,
    sarma_sts_loss,
    caporin_c1_loss,
    caporin_c2_loss,
    caporin_c3_loss,
)
from src.stats.var_backtests import run_all_var_backtests
from src.stats.model_comparison import spa_test, mcs_test
from exp.exp_1_insample import load_data
from exp.exp_2_oos import rolling_oos_forecasts, load_forecasts_cache, save_forecasts_cache

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Portfolio returns
# ---------------------------------------------------------------------------

def compute_portfolio_returns(transforms, dates, tickers, forecast_dates):
    """Extract equal-weighted portfolio returns for the OOS period.

    Parameters
    ----------
    transforms : dict
    dates : pd.DatetimeIndex
    tickers : list[str]
    forecast_dates : list[str]

    Returns
    -------
    r_p : np.ndarray, shape (T_oos,)   portfolio returns (% units)
    weights : np.ndarray, shape (N,)
    """
    N = len(tickers)
    weights = np.ones(N) / N
    returns_df = transforms["returns"]          # (T, N) DataFrame
    r_p = []
    for d in forecast_dates:
        ts = pd.Timestamp(str(d))
        if ts in returns_df.index:
            r_p.append(float(returns_df.loc[ts].values @ weights))
        else:
            r_p.append(np.nan)
    return np.array(r_p), weights


# ---------------------------------------------------------------------------
# VaR computation
# ---------------------------------------------------------------------------

def compute_var_series(forecasts, weights, alpha_var):
    """Compute VaR forecast series for each model.

    Parameters
    ----------
    forecasts : dict model_name -> (T_oos, N, N) covariance forecast arrays
    weights : np.ndarray (N,)
    alpha_var : float   1 - significance level, e.g. 0.95 for 95% VaR

    Returns
    -------
    dict model_name -> np.ndarray (T_oos,)  positive VaR magnitudes
    """
    var_series = {}
    for model_name, cov_arr in forecasts.items():
        T_oos = cov_arr.shape[0]
        var_arr = np.empty(T_oos)
        for t in range(T_oos):
            var_arr[t] = var_forecast(cov_arr[t], weights, alpha=alpha_var)
        var_series[model_name] = var_arr
    return var_series


# ---------------------------------------------------------------------------
# VaR evaluation
# ---------------------------------------------------------------------------

def evaluate_var(r_p, var_series, alpha_tail):
    """Run all VaR backtests and economic loss functions for each model.

    Parameters
    ----------
    r_p : np.ndarray (T_oos,)   realised portfolio returns
    var_series : dict model_name -> (T_oos,) VaR forecasts (positive magnitude)
    alpha_tail : float   tail probability = 1 - confidence, e.g. 0.05

    Returns
    -------
    dict with backtest results and economic losses per model
    """
    results = {}

    for model_name, var_fc in var_series.items():
        # Violations: I_t = 1 when r_p_t < -VaR_t
        valid = ~(np.isnan(r_p) | np.isnan(var_fc))
        r_v   = r_p[valid]
        var_v = var_fc[valid]
        violations = (r_v < -var_v).astype(int)

        # All backtests
        bt = run_all_var_backtests(violations, alpha=alpha_tail)

        # Economic losses
        sts = sarma_sts_loss(r_v, var_v)
        c1  = caporin_c1_loss(r_v, var_v)
        c2  = caporin_c2_loss(r_v, var_v)
        c3  = caporin_c3_loss(r_v, var_v)

        results[model_name] = {
            "backtest": bt,
            "mean_sts_loss": float(np.mean(sts)),
            "mean_c1_loss":  float(np.mean(c1)),
            "mean_c2_loss":  float(np.mean(c2)),
            "mean_c3_loss":  float(np.mean(c3)),
            "_sts": sts,
            "_c1":  c1,
            "_c2":  c2,
            "_c3":  c3,
        }

    # SPA and MCS on each economic loss function
    spa_mcs_results = {}
    for loss_name in ("sts", "c1", "c2", "c3"):
        losses_dict = {k: v[f"_{loss_name}"] for k, v in results.items()}
        spa_res = spa_test(losses_dict, benchmark="DCC-GARCH", n_bootstrap=500, seed=42)
        mcs_res = mcs_test(losses_dict, alpha=0.10, n_bootstrap=500, seed=42)
        spa_mcs_results[loss_name] = {
            "spa_pvalues":  {k: round(v, 4) for k, v in spa_res.items()},
            "mcs_survivors": mcs_res,
        }

    # Remove raw loss arrays before serialisation
    for model_name in results:
        for k in ("_sts", "_c1", "_c2", "_c3"):
            del results[model_name][k]

    return {"per_model": results, "spa_mcs": spa_mcs_results}


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_results(results: dict, universe: str, alpha_tail: float,
                 output_dir: str = "results") -> None:
    """Save VaR results as JSON and Markdown."""
    os.makedirs(output_dir, exist_ok=True)
    pct_str = f"{int(round((1-alpha_tail)*100))}pct"
    stem = f"exp3_var_{universe}_{pct_str}"

    json_path = os.path.join(output_dir, f"{stem}.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved JSON → %s", json_path)

    lines = [
        f"# Experiment 3 – VaR Backtesting ({universe.upper()}, {100*(1-alpha_tail):.0f}% VaR)",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Violation Statistics",
        "| Model | N_obs | N_viol | Rate | Expected | Kupiec p | CC p |",
        "|-------|-------|--------|------|----------|----------|------|",
    ]
    for model, info in results["per_model"].items():
        bt = info["backtest"]
        lines.append(
            f"| {model} | {bt['n_obs']} | {bt['n_violations']} |"
            f" {bt['violation_rate']:.4f} | {bt['expected_violations']:.1f} |"
            f" {bt['kupiec_uc']['pval']:.4f} | {bt['christoffersen_cc']['pval']:.4f} |"
        )
    lines += [
        "",
        "## Mean Economic Losses",
        "| Model | STS | C1 | C2 | C3 |",
        "|-------|-----|----|----|-----|",
    ]
    for model, info in results["per_model"].items():
        lines.append(
            f"| {model} | {info['mean_sts_loss']:.6f} | {info['mean_c1_loss']:.6f} |"
            f" {info['mean_c2_loss']:.6f} | {info['mean_c3_loss']:.6f} |"
        )
    for loss_name in ("sts", "c1", "c2", "c3"):
        sm = results["spa_mcs"][loss_name]
        lines += [
            "",
            f"## SPA / MCS on {loss_name.upper()} loss",
            "| Model | SPA p-value |",
            "|-------|-------------|",
        ]
        for k, v in sm["spa_pvalues"].items():
            lines.append(f"| {k} | {v:.4f} |")
        lines.append("MCS survivors: " + ", ".join(sm["mcs_survivors"]))

    md_path = os.path.join(output_dir, f"{stem}.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info("Saved Markdown → %s", md_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Experiment 3: VaR backtesting")
    parser.add_argument("--universe", choices=["etf", "fx"], default="etf")
    parser.add_argument(
        "--alpha", type=float, default=0.05,
        help="Tail probability: 0.05 for 95%% VaR, 0.01 for 99%% VaR"
    )
    parser.add_argument(
        "--refit-freq", type=int, default=1,
        help="Re-estimate parameters every N OOS steps (default 1 = daily). "
             "Larger values reduce runtime; parameters are cached between refits.",
    )
    args = parser.parse_args()
    alpha_tail = args.alpha

    logger.info(
        "=== Experiment 3: VaR  [%s, %d%% VaR] ===",
        args.universe.upper(), int(round((1 - alpha_tail) * 100))
    )

    transforms, dates, rcov, tickers = load_data(args.universe)
    logger.info("Full dataset: T=%d, N=%d", len(dates), len(tickers))

    N = len(tickers)
    weights = np.ones(N) / N

    # Load cached OOS forecasts from exp_2 if available (avoids re-running the OOS loop)
    forecasts, forecast_dates = load_forecasts_cache(args.universe)
    if forecasts is None:
        logger.info("No forecast cache found – running OOS estimation loop …")
        forecasts, forecast_dates = rolling_oos_forecasts(
            transforms, dates, tickers, refit_freq=args.refit_freq
        )
        save_forecasts_cache(forecasts, forecast_dates, args.universe)
    else:
        logger.info("Using cached OOS forecasts from exp_2.")

    # Portfolio returns in OOS period
    r_p, weights = compute_portfolio_returns(transforms, dates, tickers, forecast_dates)

    # VaR series
    var_series = compute_var_series(forecasts, weights, alpha_var=1.0 - alpha_tail)

    # Backtests and economic losses
    results = evaluate_var(r_p, var_series, alpha_tail)

    # Summary logging
    for model, info in results["per_model"].items():
        bt = info["backtest"]
        logger.info(
            "%s: %d violations / %d obs (rate=%.4f, Kupiec p=%.4f)",
            model, bt["n_violations"], bt["n_obs"],
            bt["violation_rate"], bt["kupiec_uc"]["pval"]
        )

    save_results(results, args.universe, alpha_tail)
    logger.info("=== Experiment 3 complete ===")


if __name__ == "__main__":
    main()
