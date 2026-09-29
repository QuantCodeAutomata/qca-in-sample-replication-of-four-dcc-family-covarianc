# Experiment 2 – Out-of-sample OOS (ETF)
Generated : 2026-09-29 04:39:59
OOS period: 2016-01-04 – 2018-12-31
OOS obs.  : 753

## Mean Frobenius Loss
| Model | Mean Frobenius Loss |
|-------|-------------------|
| DCC-GARCH | 10.868116 |
| DCC-CARR | 16.780518 |
| DCC-RGARCH | 11.884601 |
| DCC-OHLC | 11.901683 |

## SPA Test (benchmark = DCC-GARCH)
| Model | p-value |
|-------|---------|
| DCC-GARCH | 1.0000 |
| DCC-CARR | 0.9740 |
| DCC-RGARCH | 0.8280 |
| DCC-OHLC | 0.7840 |

## Model Confidence Set (90 %)
Survivors: DCC-GARCH, DCC-RGARCH, DCC-OHLC
