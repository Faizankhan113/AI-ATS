# Machine learning: feature engineering reference

The BTC direction model was developed and tested over three months. Its input contract is an ordered vector of **115 features**, calculated by the same module during training and live inference. The objective is to represent price movement, momentum, volatility, candle structure, volume, time context and market regimes without giving an hourly prediction access to future observations.

**Implementation:** [`ml_engine/features.py`](../ml_engine/features.py). The exact feature order is `MODEL_FEATURES`; `FEATURES_ALL` is a separate, more general collection. The pipeline computes intermediate columns and optional taker/order-flow statistics that are not necessarily inputs to this particular model.

## Input and temporal contract

- Ascending hourly OHLCV rows indexed by candle opening time in UTC (naive UTC timestamps in the live cache). At inference, the latest row must represent a completed candle.
- `open`, `high`, `low`, `close` and `volume` are the required raw market fields. Trade counts, quote volume and taker volume support additional features when available.
- Rolling windows count observations, not elapsed hours. Missing hours distort both window interpretation and time alignment; continuity warnings do not repair gaps.
- The computation order is higher-timeframe aggregation → base features → reference-asset features → candle geometry → regime features → lags.

## Notation and numerical conventions

Let $O_t,H_t,L_t,C_t,V_t$ denote the current candle. Let $S_n(x)$ be a trailing rolling mean, $s_n(x)$ the pandas rolling sample standard deviation, $E_n(x)$ the pandas exponentially weighted mean (`ewm(span=n).mean()`, default adjusted weights), and $I(P)$ the indicator of a predicate. $R_n(t)=C_t/C_{t-n}-1$ is the fractional return. $\epsilon=10^{-8}$ appears only where the code adds it. The symbol $\operatorname{lag}_k(x)$ means $x_{t-k}$.

RSI, ATR and ADX follow the installed `pandas_ta` implementation, rather than an independently reimplemented approximation. RSI conceptually compares smoothed positive and negative price changes, ATR smooths true range, and ADX derives trend strength from directional movement. Exact library versions and optional backends matter for numerical reproducibility. No normalization or standardization beyond the formulas below is applied before the tree model.

## Complete model feature reference

The groups below are explanatory, not the actual column order. All 115 names appear in the ordered contract in the source. A suffix set in a row represents a separate input for each listed value.

### Price, momentum and RSI

| Model inputs | Calculation / interpretation |
|---|---|
| `return_1`, `return_3`, `return_6`, `return_12`, `return_24`, `return_48` | $R_n(t)$ at the corresponding horizon. |
| `momentum_6`, `momentum_12`, `momentum_24` | Same fractional-return formula at the indicated horizons; retained alongside the return features for compatibility. |
| `RSI_7`, `RSI_14`, `RSI_21` | `ta.rsi(close, length=n)`. |
| `rsi_oversold`, `rsi_overbought` | RSI14 below 30 or above 70 respectively. |
| `rsi_slope` | RSI14 minus RSI14 three observations earlier. |
| `rsi_divergence` | RSI14 minus RSI7; a difference between indicator horizons, not price/indicator divergence detection. |
| `rsi_extreme_low`, `rsi_extreme_high`, `rsi_midpoint` | RSI14 below 20, above 80, or strictly between 45 and 55. |
| `up_streak_count` | Zero-based cumulative count within a run of positive one-period return signs; zero outside positive runs. |

### Moving averages, MACD, bands and volatility

| Model inputs | Calculation / interpretation |
|---|---|
| `price_vs_sma24`, `price_vs_sma50` | $C_t/S_n(C)-1$, for 24 and 50 observations. |
| `macd` | $E_{12}(C)-E_{26}(C)$. |
| `macd_signal`, `macd_hist` | $E_9(\mathrm{MACD})$; MACD minus its signal line. |
| `macd_cross` | Indicator that histogram sign differs from the preceding sign. |
| `bb_position` | $(C_t-B_l)/(B_u-B_l+\epsilon)$, where $B_u=S_{24}(C)+2s_{24}(C)$ and $B_l=S_{24}(C)-2s_{24}(C)$. |
| `bb_width` | $(B_u-B_l)/S_{24}(C)$. |
| `volatility`, `volatility_48` | Rolling standard deviation of one-period fractional returns over 24 or 48 rows; not annualized. |
| `atr_ratio` | `ta.atr(high, low, close, length=14)` divided by close. |
| `vol_regime` | Current 24-row return volatility exceeds its own 168-row mean. |

### Volume and price structure

| Model inputs | Calculation / interpretation |
|---|---|
| `volume_ratio` | $V_t/(S_{24}(V)+\epsilon)$. |
| `volume_spike` | Volume ratio greater than 2. |
| `volume_change` | $V_t/V_{t-1}-1$. |
| `buy_pressure` | $(C_t-L_t)/(H_t-L_t+\epsilon)$; close-location proxy, not observed aggressor volume. |
| `volume_pressure` | Buy pressure multiplied by volume ratio. |
| `volume_accel` | Current volume ratio divided by its value three rows earlier plus epsilon. |
| `range` | $(H_t-L_t)/C_t$. |
| `position_in_range` | $(C_t-\min_{24}L)/(\max_{24}H-\min_{24}L+\epsilon)$. |
| `dist_from_high_24`, `dist_from_low_24` | $(\max_{24}H-C_t)/C_t$ and $(C_t-\min_{24}L)/C_t$. |
| `near_high`, `near_low` | Corresponding normalized distance less than 0.005. |
| `close_vs_open`, `high_vs_close`, `low_vs_close` | $(C_t-O_t)/O_t$, $(H_t-C_t)/C_t$, $(C_t-L_t)/C_t$. |

### Time context

| Model inputs | Calculation / interpretation |
|---|---|
| `hour`, `day_of_week` | UTC opening hour; Monday = 0, Sunday = 6. |
| `is_us_hours`, `is_asia_hours` | Inclusive UTC hour ranges 13–21 and 1–8 respectively; fixed clock proxies, not exchange calendars or DST-aware sessions. |
| `is_weekend`, `is_monday`, `is_friday` | Day of week at least 5, equal to 0, or equal to 4. |

### Reference-asset context

Let $Q_t$ be reference close and $W_t$ reference volume. `build_all_features(raw, ref=None)` uses the traded asset itself when a separate reference is not provided. A supplied reference is reindexed to the traded timestamps.

| Model inputs | Calculation / interpretation |
|---|---|
| `btc_return_1`, `btc_return_2`, `btc_return_3`, `btc_return_6`, `btc_return_12` | $Q_t/Q_{t-n}-1$. |
| `btc_rsi_7`, `btc_rsi_14`, `btc_rsi_21` | Reference RSI for each length. |
| `btc_volatility` | Rolling 24-row standard deviation of one-period reference returns. |
| `btc_volume_ratio` | $W_t/S_{24}(W)$ (no epsilon in this formula). |
| `btc_macd` | $E_{12}(Q)-E_{26}(Q)$. |
| `eth_btc_ratio` | $C_t/Q_t$. Historical name retained in the feature schema. |
| `eth_btc_momentum` | Six-row fractional change of the price ratio. |
| `btc_lead_1` | One-period reference return shifted by one row; a lagged observation, not a future value. |
| `btc_eth_agreement` | Equality of signs of current traded and reference one-period returns. |

The BTC model's training reference used the same BTC candle series for both inputs. Therefore on valid, nonzero, warmed-up rows the ratio is one, its momentum is zero, and return-sign agreement is one. Several other inputs duplicate or closely match existing features. These are intentionally preserved for training/inference compatibility, not presented as independent cross-asset information. The 115-feature count is the dimensionality of the model contract, not a claim of 115 statistically independent variables.

### Higher-timeframe context

Hourly candles are resampled into left-labelled, left-closed 4-hour and daily buckets. Aggregation uses first open, maximum high, minimum low, last close and sum of volume. Indicators are calculated on the aggregate series; then the entire aggregate feature table is shifted one bucket before joining to hourly rows and forward-filling. This preserves the training convention even when the current bucket has just finished.

| Model inputs | Calculation / interpretation |
|---|---|
| `rsi_4h`, `return_4h`, `macd_4h`, `trend_4h` | On 4-hour close: RSI14, one-bar return, EMA12 minus EMA26, close above SMA10. |
| `rsi_1d`, `return_1d`, `return_3d`, `trend_1d`, `vol_1d` | On daily close: RSI14, one- and three-bar returns, close above SMA7, seven-bar standard deviation of daily returns. |

For example, hourly rows with open times 04:00–07:00 UTC receive the 4-hour feature values from the 00:00–03:00 bucket. They do not receive values calculated from their own incomplete higher-timeframe bucket. The daily join applies the same principle to the prior UTC day. This temporal convention assumes regular, correctly aligned input. The implementation forward-fills the joined frame, not just the newly joined columns; missing-value behavior must remain consistent with training.

```mermaid
flowchart LR
    A[Hourly candles] --> B[Aggregate 4h and daily OHLCV]
    B --> C[Compute aggregate indicators]
    C --> D[Shift one aggregate bucket]
    D --> E[Join by hourly open time and forward fill]
    A --> E
    E --> F[Base, reference, candle, regime and lag features]
    F --> G[Select 115 ordered model columns]
```

### Regime detection

| Model inputs | Calculation / interpretation |
|---|---|
| `adx`, `adx_pos`, `adx_neg` | ADX14, DMP14 and DMN14 from `ta.adx`. |
| `is_trending`, `is_ranging` | ADX strictly above 25 or below 20. |
| `ema_cross` | Indicator that EMA9 exceeds EMA21 (state, not a crossover event). |
| `ema_gap` | $(E_9(C)-E_{21}(C))/C_t$. |
| `choppiness` | $100\log_{10}(\sum_{j=0}^{13}ATR_{14,t-j}/(\max_{14}H-\min_{14}L+\epsilon))/\log_{10}(14)$. The numerator is a sum of ATR values, as in the training reference, not a sum of raw true ranges. |

### Candle morphology

| Model inputs | Calculation / interpretation |
|---|---|
| `candle_body` | $\lvert C_t-O_t\rvert/(C_t+\epsilon)$. |
| `upper_wick`, `lower_wick` | $(H_t-\max(O_t,C_t))/(C_t+\epsilon)$; $(\min(O_t,C_t)-L_t)/(C_t+\epsilon)$. |
| `is_bullish` | Close strictly above open. |
| `wick_ratio` | Lower wick divided by upper wick plus epsilon. |
| `bull_streak`, `bear_streak` | Zero-based consecutive run counts of bullish or non-bullish candles, gated by the corresponding state. A doji is non-bullish. |
| `bullish_engulf`, `bearish_engulf` | Bullish: current close above open, current open below previous close and current close above previous open. Bearish: reverse inequalities. The previous candle's direction is not separately required. |

### Temporal lags and local statistics

| Model inputs | Calculation / interpretation |
|---|---|
| `return_lag_1`, `return_lag_2`, `return_lag_3`, `return_lag_4`, `return_lag_5` | One-period return shifted by the corresponding number of rows. |
| `rsi_lag_1`, `rsi_lag_2`, `rsi_lag_3`, `rsi_lag_4`, `rsi_lag_5` | RSI14 shifted by the corresponding number of rows. |
| `volume_lag_1`, `volume_lag_2`, `volume_lag_3` | Volume ratio shifted by the corresponding number of rows. |
| `return_mean_6`, `return_mean_12`, `return_std_6` | Rolling mean of one-period returns over 6 or 12 rows; rolling standard deviation over 6 rows. |
| `rsi_change_1`, `rsi_change_3`, `rsi_mean_6` | One- or three-row RSI14 difference, and rolling six-row RSI14 mean. |
| `volume_mean_6` | Six-row rolling mean of volume ratio. |

## Validation design

[`tests/test_ml_model.py`](../tests/test_ml_model.py) compares feature values to the independent [training reference](../tests/fixtures/training_reference.py) after a 400-row warm-up, with relative tolerance $10^{-6}$ and absolute tolerance $10^{-9}$. It checks that extra live columns do not alter the model inputs, that reference-asset behavior is preserved, and that the newest 30 rows computed from a 4,000-row rolling history agree with a 9,000-row synthetic history within a relative tolerance of $10^{-3}$. These tests target consistency, not predictive power.

The static 115-name ordering check has passed. Numerical feature parity requires the real `pandas_ta` dependency; see [verification](verification.md) for the execution boundary. A minimum inference history check alone does not establish indicator convergence, freshness or complete data.

Next: [target construction, model training and evaluation](ml-training-and-evaluation.md).
