# Experiment 3 – VaR Backtesting (ETF, 95% VaR)
Generated: 2026-09-29 04:43:13

## Violation Statistics
| Model | N_obs | N_viol | Rate | Expected | Kupiec p | CC p |
|-------|-------|--------|------|----------|----------|------|
| DCC-GARCH | 754 | 41 | 0.0544 | 37.7 | 0.5864 | 0.4505 |
| DCC-CARR | 754 | 35 | 0.0464 | 37.7 | 0.6481 | 0.5349 |
| DCC-RGARCH | 754 | 39 | 0.0517 | 37.7 | 0.8289 | 0.4119 |
| DCC-OHLC | 754 | 37 | 0.0491 | 37.7 | 0.9066 | 0.3260 |

## Mean Economic Losses
| Model | STS | C1 | C2 | C3 |
|-------|-----|----|----|-----|
| DCC-GARCH | 0.008240 | 0.021468 | 0.011121 | 0.015859 |
| DCC-CARR | 0.006857 | 0.017574 | 0.008875 | 0.013224 |
| DCC-RGARCH | 0.008175 | 0.021380 | 0.011195 | 0.015364 |
| DCC-OHLC | 0.007972 | 0.020945 | 0.010804 | 0.015161 |

## SPA / MCS on STS loss
| Model | SPA p-value |
|-------|-------------|
| DCC-GARCH | 1.0000 |
| DCC-CARR | 0.0040 |
| DCC-RGARCH | 0.4420 |
| DCC-OHLC | 0.3000 |
MCS survivors: DCC-CARR

## SPA / MCS on C1 loss
| Model | SPA p-value |
|-------|-------------|
| DCC-GARCH | 1.0000 |
| DCC-CARR | 0.0040 |
| DCC-RGARCH | 0.4600 |
| DCC-OHLC | 0.3520 |
MCS survivors: DCC-CARR

## SPA / MCS on C2 loss
| Model | SPA p-value |
|-------|-------------|
| DCC-GARCH | 1.0000 |
| DCC-CARR | 0.0020 |
| DCC-RGARCH | 0.5660 |
| DCC-OHLC | 0.3580 |
MCS survivors: DCC-GARCH, DCC-CARR, DCC-OHLC

## SPA / MCS on C3 loss
| Model | SPA p-value |
|-------|-------------|
| DCC-GARCH | 1.0000 |
| DCC-CARR | 0.0080 |
| DCC-RGARCH | 0.2580 |
| DCC-OHLC | 0.1960 |
MCS survivors: DCC-CARR
