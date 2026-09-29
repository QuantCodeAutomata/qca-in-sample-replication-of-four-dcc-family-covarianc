# AGENTS.md – Repository knowledge for OpenHands

## Project

DCC-family covariance model replication.  Implements Engle (2002), Tse-Tsui (2002),
Aielli cDCC (2013), and Popov OHLC-DCC (2016) on two 5-asset universes.

**Universe A – ETFs**: SPYG, AGG, IYR, USO, GLD  
**Universe B – FX**: C:EURUSD, C:USDJPY, C:GBPUSD, C:AUDUSD, C:USDCAD  
**Period**: 2012-01-03 – 2018-12-31

---

## Directory layout

```
data/
    fetch.py          – Massive RESTClient wrappers (daily OHLC + 5-min intraday)
    preprocess.py     – OHLC transforms: returns, Parkinson σ², Popov W, ranges
src/
    realized_cov.py   – Synchronized intraday RC matrices (sum of outer products)
    data/
        transforms.py – Numpy-array OHLC transforms (log_returns, parkinson_variance,
                        garman_klass_variance, rogers_satchell_variance,
                        ohlc_range, compute_W_kt, ohlc_is_valid)
    models/
        base.py       – DCCBase ABC; engle_dcc_filter, engle_dcc_loglik, nearPD
        dcc_garch.py  – DCCGARCH: GARCH(1,1) + Tse-Tsui DCC
        dcc_carr.py   – DCCCARR:  CARR(1,1) + Engle DCC
        dcc_rgarch.py – DCCRGARCH: RGARCH(1,1) Parkinson + Engle DCC
        dcc_ohlc.py   – DCCOHLC:  RGARCH(1,1) Parkinson + Popov direct corr
    stats/
        losses.py           – Frobenius loss, VaR forecast, STS/C1/C2/C3 losses
        model_comparison.py – Rivers-Vuong, SPA (Hansen 2005), MCS (HLN 2011)
        var_backtests.py    – Kupiec, Christoffersen, Candelon GMM, run_all_var_backtests
exp/
    exp_1_insample.py – In-sample full-period fit + losses + RV/SPA/MCS
    exp_2_oos.py      – Rolling OOS covariance forecast + Frobenius SPA/MCS
    exp_3_var.py      – Rolling OOS VaR + backtests + economic losses SPA/MCS
tests/
    test_models.py    – 21 pytest tests for DCCGARCH/CARR/RGARCH/OHLC
    test_stats.py     – 35 pytest tests for losses, backtests, model comparison
    test_data.py      – 28 pytest tests for OHLC transforms (numpy + pandas API)
results/            – Output JSON and Markdown (excluded from git)
conftest.py         – Adds project root to sys.path for pytest
```

---

## Key constants (data/fetch.py)

| Name | Value |
|------|-------|
| `DATE_START` | `'2012-01-03'` |
| `DATE_END` | `'2018-12-31'` |
| `ETF_OUTLIERS` | `['2015-08-24']` (ETF flash crash) |
| `FX_OUTLIERS` | `['2016-06-23', '2016-10-07']` (Brexit, GBP flash crash) |

---

## Data transforms (data/preprocess.py)

All from `compute_daily_transforms(panel, tickers)`:

| Key | Formula |
|-----|---------|
| `returns` | 100 · ln(C/O) |
| `H_o` | ln(H/O) |
| `L_o` | ln(L/O) |
| `C_o` | ln(C/O) |
| `W` | H_o + L_o − C_o  (Popov balanced excess) |
| `range_pct` | 100 · ln(H/L) |
| `parkinson` | range_pct² / (4 ln 2) |

`compute_demeaned_returns` removes the constant mean (gamma_k0 = sample mean).

---

## Realized covariance (src/realized_cov.py)

- Session: 09:30–16:00.  First intraday bar of each day is **dropped** (overnight jump).
- Synchronization: intersection of timestamps across all N tickers per day.
- `RC_t = R' R` where R is (M × N); result is symmetrized.
- Returns `dict[str, np.ndarray]`, keys are `'YYYY-MM-DD'`.

---

## Dependencies

See `requirements.txt`.  All packages confirmed importable:
numpy, pandas, scipy, matplotlib, seaborn, arch, numba, statsmodels,
scikit-learn, massive, quantstats, pytest, tqdm.

**Massive API**: set `MASSIVE_API_KEY` (or `MASSIVE_TOKEN`) env var before
calling `get_client()`.

---

## Conventions

- Panel data: `pd.DataFrame` with `pd.MultiIndex` columns `(ticker, field)`.
- All returns and ranges are expressed in **percent** (×100).
- RC matrices are (N × N) `np.ndarray`; PSD is enforced via symmetrization.
- Outlier dates are removed at the `align_panel` stage (daily) and inside
  `compute_realized_covariance` (intraday).

---

## src/models/ – DCC Model Implementations

### Class hierarchy

```
DCCBase (base.py)          – abstract base, shared utilities, AIC/BIC
├── DCCGARCH (dcc_garch.py)   – GARCH(1,1) + Tse-Tsui DCC
├── DCCCARR  (dcc_carr.py)    – CARR(1,1)  + Engle DCC
├── DCCRGARCH(dcc_rgarch.py)  – RGARCH(1,1)+ Engle DCC (Parkinson proxy)
└── DCCOHLC  (dcc_ohlc.py)   – RGARCH(1,1)+ Popov OHLC DCC
```

### fit() signatures

```python
DCCGARCH(n_assets, M=30).fit(returns)
DCCCARR(n_assets).fit(returns, ranges=…)          # or highs=…, lows=…
DCCCARR(n_assets).fit(returns, highs=…, lows=…)
DCCRGARCH(n_assets).fit(returns, highs=…, lows=…)
DCCOHLC(n_assets, no=5).fit(returns, opens=…, highs=…, lows=…, closes=…)
```

All arrays are `np.ndarray` of shape (T, N) with raw **price levels** for OHLC
and **percentage log-returns** (100·ln(C/O)) for `returns`.

### Outputs (all models)

```
model.h_filtered    (T, N)    conditional variances or scaled ranges
model.cor_filtered  (T, N, N) conditional correlations (diag = 1)
model.cov_filtered  (T, N, N) conditional covariances (symmetric)
model.params_stage1 list[ndarray], length N, each [a0, a1, b1]
model.params_stage2 ndarray [zeta1, theta1]
model.total_loglik  float
model.aic / .bic    float
model.forecast_one_step(returns, **ohlc_kwargs)  -> (N, N)
model.filter_covariances(returns, params_dict, **ohlc_kwargs) -> (h, cor, cov)
```

### Stage-2 log-likelihood decomposition

Engle-Sheppard two-step:
```
LL_1 = -½ Σ_t Σ_k [log h_kt + z²_kt]     (per-asset Gaussian/exponential)
LL_2 = -½ Σ_t [log|cor_t| + z_t' cor⁻¹_t z_t - z_t' z_t]
total = LL_1 + LL_2
```

### Numerical details

- Optimizer: L-BFGS-B (scipy.optimize.minimize), bounds: positivity + a+b < 1
- Numba `@njit(cache=True)` for univariate recursion kernels
- Tse-Tsui Xi and Popov Phi precomputed once before optimization (no dependence on stage-2 params)
- Popov denominator clipped to ≥1e-16 (short windows can produce negative values)
- Off-diagonal correlation clipped to (-0.999, 0.999)
- DCCBase.nearPD() available for eigenvalue flooring when needed

### n_params count

`3*N` (stage-1) + `2` (stage-2 DCC) + `N` (means) = `4*N + 2` per model.

---

## src/stats/ – Statistical modules

### losses.py

```python
frobenius_loss(cov_pred, cov_realized)          -> float   # Tr[(A-B)'(A-B)]
frobenius_loss_series(cov_preds, rcov, dates)   -> (T,)    # per-day; NaN on missing
portfolio_variance_forecast(cov, weights)        -> float   # w'Σw
var_forecast(cov, weights, alpha=0.95)           -> float   # z_α * σ_p  (positive)
# VaR economic losses (return 0 where no violation):
sarma_sts_loss(r_p, var_series)                 -> (T,)    # (r+VaR)² on violation
caporin_c1_loss(r_p, var_series)                -> (T,)    # |1 - |r|/VaR|
caporin_c2_loss(r_p, var_series)                -> (T,)    # (|r|-VaR)²/VaR
caporin_c3_loss(r_p, var_series)                -> (T,)    # |r+VaR|
```

Convention: VaR is a **positive** magnitude; violation when `r_p < -VaR`.

### model_comparison.py

```python
rivers_vuong_test(ll_m, ll_b, ll_m_series, ll_b_series)
    -> (stat, pval)   # two-sided normal test; d = ll_m - ll_b

spa_test(losses_dict, benchmark, n_bootstrap=1000, block_size=5, seed=42)
    -> {model_name: pval}   # stationary bootstrap; 1.0 for benchmark itself

mcs_test(losses_dict, alpha=0.10, n_bootstrap=1000, block_size=5, seed=42)
    -> list[str]            # surviving models at (1-alpha) confidence
```

SPA/MCS use **stationary bootstrap** (Politis-Romano geometric block lengths).
NW HAC variance uses bandwidth ≈ T^(1/3).

### var_backtests.py

```python
kupiec_test(violations, alpha)              -> (LR_uc, p)
christoffersen_independence_test(violations) -> (LR_ind, p)
christoffersen_cc_test(violations, alpha)    -> (LR_cc, p)   # LR_cc = LR_uc + LR_ind
candelon_test(violations, alpha, m=5, n_mc=10000)
    -> {'uc': (stat, p), 'ind': (stat, p), 'cc': (stat, p)}
run_all_var_backtests(violations, alpha)    -> dict with all above + summary stats
```

---

## Experiment scripts (exp/)

### exp_1_insample.py
- Full-sample fit (2012-2018) of all four DCC models
- Loads data via Massive API → falls back to synthetic data on failure
- Computes Frobenius loss against realized covariance (Parkinson proxy if no intraday)
- Runs Rivers-Vuong vs DCC-GARCH, SPA, MCS
- Saves `results/exp1_insample_{universe}.{json,md}`
- Run: `python exp/exp_1_insample.py [--universe {etf,fx}]`

### exp_2_oos.py
- Fixed-width rolling window: train 2012–2015, forecast 2016–2018
- One-day-ahead covariance forecasts for all four models
- Imports `load_data` from `exp.exp_1_insample`
- Saves `results/exp2_oos_{universe}.{json,md}`
- Run: `python exp/exp_2_oos.py [--universe {etf,fx}]`

### exp_3_var.py
- Same rolling window as exp_2; equal weights w = 1/N
- Computes 95% VaR (or 99% via `--alpha 0.01`)
- All four backtests + four economic loss functions
- SPA and MCS on each loss function
- Saves `results/exp3_var_{universe}_{pct}pct.{json,md}`
- Run: `python exp/exp_3_var.py [--universe {etf,fx}] [--alpha 0.05]`

---

## Testing

Run all tests from project root:
```
python -m pytest tests/ -v
```
84 tests total (21 model + 35 stats + 28 data), all passing in ~5s after
first numba JIT compilation.

Key notes:
- All tests use **synthetic data only** – no Massive API calls
- Model fixtures have `scope="module"` (shared within test file for speed)
- Numba cache stored in `src/models/__pycache__/`; delete if import path changes
- `conftest.py` at project root adds it to `sys.path`

---

## Known issues and gotchas

- Numba cache can break if `src.models.*` is renamed or the project root changes.
  Fix: `find src/models -name '__pycache__' -type d | xargs rm -rf`
- W_kt = H_o + L_o - C_o is **exactly zero** for symmetrically generated synthetic
  OHLC (where H = max(O,C)·exp(ε), L = min(O,C)·exp(-ε)). W is non-trivial only
  for real data where intraday range > 2·|C-O|.
- Rivers-Vuong test returns stat=0, pval=1 when the per-period LL differential is
  constant (d_std = 0). Always add noise when testing the positive-stat direction.
- Popov Phi matrix is built from a rolling window of `no=5` days; the first 4 days
  use a fallback (identity or S). Forecasting requires at least no+1 observations.

