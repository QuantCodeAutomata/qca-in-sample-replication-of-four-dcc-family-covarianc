# Experiment 3 – VaR Backtesting (FX, 95% VaR)
Generated: 2026-09-29 04:44:49

## Violation Statistics
| Model | N_obs | N_viol | Rate | Expected | Kupiec p | CC p |
|-------|-------|--------|------|----------|----------|------|
| DCC-GARCH | 932 | 48 | 0.0515 | 46.6 | 0.8341 | 0.0719 |
| DCC-CARR | 932 | 47 | 0.0504 | 46.6 | 0.9521 | 0.9164 |
| DCC-RGARCH | 932 | 54 | 0.0579 | 46.6 | 0.2775 | 0.4889 |
| DCC-OHLC | 932 | 49 | 0.0526 | 46.6 | 0.7205 | 0.8677 |

## Mean Economic Losses
| Model | STS | C1 | C2 | C3 |
|-------|-----|----|----|-----|
| DCC-GARCH | 0.004554 | 0.022386 | 0.013495 | 0.007189 |
| DCC-CARR | 0.004306 | 0.021005 | 0.011291 | 0.007012 |
| DCC-RGARCH | 0.004423 | 0.023324 | 0.012177 | 0.007415 |
| DCC-OHLC | 0.004303 | 0.022358 | 0.011177 | 0.007291 |

## SPA / MCS on STS loss
| Model | SPA p-value |
|-------|-------------|
| DCC-GARCH | 1.0000 |
| DCC-CARR | 0.1180 |
| DCC-RGARCH | 0.2260 |
| DCC-OHLC | 0.2200 |
MCS survivors: DCC-GARCH, DCC-CARR, DCC-RGARCH, DCC-OHLC

## SPA / MCS on C1 loss
| Model | SPA p-value |
|-------|-------------|
| DCC-GARCH | 1.0000 |
| DCC-CARR | 0.1140 |
| DCC-RGARCH | 0.8080 |
| DCC-OHLC | 0.4880 |
MCS survivors: DCC-GARCH, DCC-CARR, DCC-OHLC

## SPA / MCS on C2 loss
| Model | SPA p-value |
|-------|-------------|
| DCC-GARCH | 1.0000 |
| DCC-CARR | 0.1300 |
| DCC-RGARCH | 0.2540 |
| DCC-OHLC | 0.2480 |
MCS survivors: DCC-GARCH, DCC-CARR, DCC-RGARCH, DCC-OHLC

## SPA / MCS on C3 loss
| Model | SPA p-value |
|-------|-------------|
| DCC-GARCH | 1.0000 |
| DCC-CARR | 0.1480 |
| DCC-RGARCH | 0.8660 |
| DCC-OHLC | 0.7460 |
MCS survivors: DCC-GARCH, DCC-CARR, DCC-RGARCH, DCC-OHLC
