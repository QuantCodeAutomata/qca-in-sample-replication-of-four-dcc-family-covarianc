# Experiment 1 – In-sample (ETF)
Generated: 2026-09-29 04:19:35
Observations: 1759

## Information Criteria
| Model | LogLik | AIC | BIC |
|-------|--------|-----|-----|
| DCC-GARCH | 1568.20 | -3092.39 | -2972.00 |
| DCC-CARR | -6137.18 | 12318.35 | 12438.75 |
| DCC-RGARCH | 1646.41 | -3248.81 | -3128.42 |
| DCC-OHLC | 1624.49 | -3204.97 | -3084.58 |

## Frobenius Loss (mean)
| Model | Mean Frobenius Loss |
|-------|-------------------|
| DCC-GARCH | 10.660512 |
| DCC-CARR | 13.178701 |
| DCC-RGARCH | 10.135685 |
| DCC-OHLC | 10.060421 |

## Rivers-Vuong vs DCC-GARCH
| Model | Stat | p-value |
|-------|------|---------|
| DCC-CARR | 0.0000 | 1.0000 |
| DCC-RGARCH | 0.0000 | 1.0000 |
| DCC-OHLC | 0.0000 | 1.0000 |

## SPA Test (benchmark = DCC-GARCH, Frobenius loss)
| Model | p-value |
|-------|---------|
| DCC-GARCH | 1.0000 |
| DCC-CARR | 0.9900 |
| DCC-RGARCH | 0.1040 |
| DCC-OHLC | 0.1160 |

## Model Confidence Set (90%)
Models in MCS: DCC-GARCH, DCC-RGARCH, DCC-OHLC
