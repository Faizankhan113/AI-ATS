# Machine learning: target construction, training and evaluation

The training workflow treats market direction as a binary classification problem over a future price-barrier outcome. It is not a one-hour return forecast or a trade-profit estimator. The prediction pipeline is deliberately shared with inference to limit training-serving skew.

**Implementation:** [`ml_engine/train.py`](../ml_engine/train.py), [`bundle.py`](../ml_engine/bundle.py), [`make_meta.py`](../ml_engine/make_meta.py), [`predictor.py`](../ml_engine/predictor.py).

## 1. Data preparation and feature contract

The CSV loader accepts `timestamp` or `open_time`, normalizes column names, sorts rows, drops missing required OHLCV fields, rejects duplicate timestamps and warns about hourly gaps. Use correctly aligned, closed UTC hourly data from the same instrument and market type. It does not enforce contiguity or validate every OHLC relationship. The timestamp parser does not explicitly convert arbitrary input time zones to naive UTC; supply the agreed representation.

`build_dataset` calls the shared feature pipeline, constructs targets, checks all selected columns and drops rows with missing selected features or unresolved labels. The standard `model_features` set preserves the exact ordered 115-input model contract. No fitted scaler is required by this implementation. See the [feature reference](ml-feature-engineering.md).

## 2. First-unambiguous-touch target

At row $i$, let the close be $C_i$, relative barrier be $b>0$, and lookahead be $L$ candles. The future high/low tests for $k=1,\ldots,L$ are:

$$U_{i,k}=I(H_{i+k}\ge C_i(1+b)),\qquad D_{i,k}=I(L_{i+k}\le C_i(1-b)).$$

Select the earliest unambiguous event:

$$k^*=\min\{k: U_{i,k}\oplus D_{i,k}=1\}.$$

If it exists, the label is $y_i=1$ when the upper barrier is touched and $y_i=0$ when the lower barrier is touched. `candles_ahead` is $k^*$. If both barriers touch in one candle, the code skips that candle and continues scanning: hourly OHLC does not establish the intrabar order. If no unambiguous event is observed, the label and horizon are missing and that row is excluded from training.

The published training CLI defaults are a 2% barrier and 240 future rows. These define the target, not the live trading configuration. A truncated history can still resolve a label if a clean hit occurs before the data ends; otherwise the label is unresolved. Consequently, evaluation is conditional on resolvable outcomes and may omit cases that would be present in an actual stream of live decisions.

### Vectorized implementation

The original loop semantics are retained using NumPy sliding-window views over future highs and lows. NaN padding prevents nonexistent future observations from becoming hits. A boolean XOR selects unambiguous candles. `argmax` finds the first clean event per row and `any` distinguishes all-false rows from a hit at the first position. Processing is chunked (default 20,000 base rows) to bound the size of temporary boolean matrices. Complexity is proportional to rows × label horizon; chunking improves memory control, not asymptotic complexity.

Example with synthetic observations and a base close of 100, barrier 2%:

| Future candle | High | Low | Outcome |
|---|---:|---:|---|
| 1 | 101 | 99 | No touch |
| 2 | 103 | 97 | Both touch; skip |
| 3 | 101 | 98 | Lower only; label 0, horizon 3 |

The reference tests compare both output arrays (label and candles ahead) against an independent loop on two barrier/horizon combinations. They require the ML test dependencies and are not claimed as executed in the current offline environment.

## 3. Chronological evaluation and purging

A random split is unsuitable for this temporal target. The training tool supports calendar-month validation and a held-out test month, with optional walk-forward evaluation across consecutive test months. In deployment mode it uses the last configured number of calendar months for validation and earlier data for training; no held-out test month is returned.

For validation start $v_0$, validation end $v_1$ and purge duration $P$, the masks are:

- Training: $t<v_0-P$.
- Validation: $v_0\le t<v_1-P$.
- Held-out test (when selected): $v_1\le t<t_1$, the requested month.

The default purge duration in clock hours equals the lookahead count. It is designed to prevent training and validation targets from reaching across the next split boundary when candles are contiguous and hourly. The user can change or disable the purge; missing candle hours break the row-count-to-clock-time guarantee. The pipeline constructs labels over the entire supplied history before splitting. A test-month row can therefore resolve after that month ends if subsequent observations are supplied. Report the data cutoff and target policy alongside any evaluation; this is classification evaluation, not an execution backtest or a claim of a leakage-free research process under all data conditions.

```mermaid
flowchart LR
    A[Earlier training rows] --> B[Purged boundary]
    B --> C[Chronological validation]
    C --> D[Purged boundary]
    D --> E[Held-out test month]
```

Each walk-forward month trains another model using the corresponding historical train/validation split. Validation controls early stopping; the test set is not passed to `fit`. Reusing reported test results for tuning would compromise its held-out interpretation. The CLI saves the last trained model when saving is enabled.

## 4. CatBoost training

The implementation uses `CatBoostClassifier` with an evaluation set and `use_best_model=True`. The following are the defaults in the published training module, not a claim about the active production bundle's exact training run.

| Parameter | Default |
|---|---:|
| Maximum iterations | 10,000 |
| Tree depth | 8 |
| Learning rate | 0.01 |
| L2 leaf regularization | 5 |
| Minimum data in leaf parameter | 10 |
| Subsample | 0.9 |
| Column sampling per level | 0.9 |
| Early stopping rounds | 300 |
| Evaluation metric | AUC |
| Random seed | 42 |

The evaluation set guides best-iteration selection. Actual tree count can be lower than the cap; the effective behavior of individual parameters depends on CatBoost's training options and version. Training rejects splits with fewer than 1,000 train or 100 validation rows.

## 5. Metrics aligned with decision rules

Given upward-class output $p_i$, the training report sweeps symmetric thresholds $q\in\{0.55,0.60,0.65,0.70\}$:

$$\hat d_i=\begin{cases}\text{LONG}&p_i\ge q\\\text{SHORT}&p_i\le 1-q\\\text{NEUTRAL}&\text{otherwise.}\end{cases}$$

The report computes ROC AUC (when both classes exist), observed UP label fraction, selected-signal count, and directional accuracy over selected signals only. If $N_L,N_S$ are the long/short counts and $H_L,H_S$ the correct labels in those sets, selected accuracy is $(H_L+H_S)/(N_L+N_S)$; no selected signals yields an undefined accuracy. The printed `per_day` divides count by the number of labelled rows divided by 24, not the elapsed calendar duration. It is a density proxy affected by excluded observations. No calibration step, transaction costs, position overlap, funding, slippage or fill simulation is included in this metric. AUC measures ranking, not trading profitability.

No original evaluation numbers are published here because the training data, historical results and production artifact are withheld. Synthetic correctness tests are not substitute performance measurements.

## 6. Reproducible local entry points

With a compatible ML environment and your own aligned hourly candle CSV, a research-only run can use:

```sh
python -m ml_engine.train --csv example-data/candles/btc_raw.csv --symbol BTCUSDT \
  --test-month YYYY-MM --val-months 12 --walk-forward 3 --no-save
```

Replace `YYYY-MM` with a real test month supported by the dataset. For model export, omit test-only flags and use `--out example-data/models/demo_btc`; no exchange access is involved. The default input timeframe is hourly; the interval argument describes the exported bundle rather than converting data to a new frequency.

The bundle contains `model.cbm` and `meta.json`. Metadata stores the symbol, interval, feature order, creation time, intended month, label description, library versions and example thresholds. The save path checks ordered thresholds; a final self-check reloads the exported bundle and compares one probability from the serving wrapper against the loaded model. This validates the export/inference interface, not generalization. `make_meta` can package a pre-existing named binary model after checking class labels and whether its features are producible by a synthetic frame. It does not prove how the model was trained.

See [ML engine architecture](machine-learning.md) for runtime integration and [verification](verification.md) for test results and limitations.
