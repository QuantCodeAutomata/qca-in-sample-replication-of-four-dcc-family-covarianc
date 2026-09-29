# DCC-Family Covariance Model Replication

Replication and extension of DCC-family multivariate volatility models
(Engle 2002; Tse & Tsui 2002; Aielli 2013; Popov 2016) using OHLC and
realized-covariance data for ETF and FX universes.

---

## Project layout

```
data/
    fetch.py        – Massive API wrappers for daily OHLC & 5-min intraday bars
    preprocess.py   – Daily transforms: returns, Parkinson, Popov W, OHLC ratios

src/
    realized_cov.py – Synchronized intraday RC matrix computation
    models/         – DCC / cDCC / OHLC-DCC model implementations (forthcoming)
    stats/          – Likelihood, diagnostic, and forecast evaluation utilities

exp/                – Experiment scripts and notebooks
tests/              – Unit and integration tests
results/            – Saved estimates, tables, and figures
```

---

## Universes

| Universe | Tickers | Period |
|----------|---------|--------|
| ETF (5 assets) | SPYG, AGG, IYR, USO, GLD | 2012-01-03 – 2018-12-31 |
| FX  (5 pairs)  | EUR/USD, USD/JPY, GBP/USD, AUD/USD, USD/CAD | 2012-01-03 – 2018-12-31 |

---

## Data pipeline

```
fetch_daily_ohlc()   →  align_panel()  →  compute_daily_transforms()
                                              ├── returns      (100·ln C/O)
                                              ├── H_o, L_o, C_o
                                              ├── W            (Popov)
                                              ├── range_pct    (100·ln H/L)
                                              └── parkinson    (R²/4ln2)

fetch_intraday_ohlc() → load_or_compute_rcov()  →  RC_t  (N×N per day)
```

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your Massive API key
export MASSIVE_API_KEY=<your_key>

# 3. Fetch and preprocess data (example)
python - <<'EOF'
from data import (
    ETF_TICKERS, DATE_START, DATE_END, ETF_OUTLIERS,
    fetch_daily_ohlc, fetch_intraday_ohlc, align_panel,
    compute_daily_transforms,
)
from src.realized_cov import load_or_compute_rcov

tickers = list(ETF_TICKERS)
daily   = fetch_daily_ohlc(ETF_TICKERS, DATE_START, DATE_END)
panel   = align_panel(daily, ETF_OUTLIERS)
xf      = compute_daily_transforms(panel, tickers)

intra   = fetch_intraday_ohlc(ETF_TICKERS, DATE_START, DATE_END, multiplier=5)
rcov    = load_or_compute_rcov(intra, panel.index, tickers, outlier_dates=ETF_OUTLIERS)
print(f'RC matrices computed: {len(rcov)}')
EOF
```

---

## Requirements

See `requirements.txt`.  Python 3.10+ recommended.

---

## References

- Engle, R. F. (2002). Dynamic conditional correlation. *JBES*, 20(3), 339–350.
- Tse, Y. K., & Tsui, A. K. C. (2002). A multivariate GARCH model with time-varying correlations. *JBES*, 20(3), 351–362.
- Aielli, G. P. (2013). Dynamic conditional correlation: On properties and estimation. *JBES*, 31(3), 282–299.
- Popov, V. (2016). Semiparametric estimation of dynamic conditional correlation models. *Journal of Econometrics*, 191(2), 524–543.
