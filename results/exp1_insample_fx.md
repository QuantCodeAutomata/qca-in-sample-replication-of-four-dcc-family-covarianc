# Experiment 1 – In-sample (FX)
Generated: 2026-09-29 04:26:51
Observations: 2174

## Information Criteria
| Model | LogLik | AIC | BIC |
|-------|--------|-----|-----|
| DCC-GARCH | 4344.25 | -8644.51 | -8519.45 |
| DCC-CARR | -5165.77 | 10375.55 | 10500.60 |
| DCC-RGARCH | 4459.11 | -8874.22 | -8749.17 |
| DCC-OHLC | 4430.49 | -8816.97 | -8691.92 |

## Frobenius Loss (mean)
| Model | Mean Frobenius Loss |
|-------|-------------------|
| DCC-GARCH | 0.621919 |
| DCC-CARR | 0.653981 |
| DCC-RGARCH | 0.652446 |
| DCC-OHLC | 0.632890 |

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
| DCC-CARR | 0.9840 |
| DCC-RGARCH | 0.8740 |
| DCC-OHLC | 0.7180 |

## Model Confidence Set (90%)
Models in MCS: DCC-GARCH, DCC-CARR, DCC-RGARCH, DCC-OHLC
