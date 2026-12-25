# BTC machine learning engine

The CatBoost-based market-direction engine represents three months of independent model development and testing. Its design spans the complete path from hourly market data and mathematical feature construction through target engineering, time-aware evaluation, model packaging and integration into a multi-market trading system. The feature, training, inference and decision implementations are included; private datasets, trained model artifacts and live configuration are not.

## Model development at a glance

| Design area | Implementation |
|---|---|
| Inputs | 115 ordered features; hourly OHLCV with completed 4-hour and daily context |
| Learning objective | Binary first-unambiguous-touch price-barrier classification |
| Target efficiency | Chunked NumPy sliding-window implementation preserving reference loop semantics |
| Evaluation | Calendar-month train/validation/test splits, configurable label-horizon purge, walk-forward mode |
| Estimator | CatBoost classifier with validation-driven early stopping |
| Inference | Shared feature pipeline, named model inputs, binary class validation and neutral decision region |
| Lifecycle | Model/metadata bundle, file-change detection, guarded reload and monthly operational control |

Read the [complete mathematical feature reference](ml-feature-engineering.md) and [training and evaluation design](ml-training-and-evaluation.md) for exact formulas, examples and assumptions.

## Offline-to-production architecture

```mermaid
flowchart TD
    A[Hourly historical candles] --> F[Shared feature engineering]
    A --> L[Future barrier label construction]
    F --> D[Labelled feature dataset]
    L --> D
    D --> S[Chronological splits and purging]
    S --> T[CatBoost training and evaluation]
    T --> B[Model binary and metadata]
    C[Closed hourly live candle cache] --> G[Same feature engineering]
    G --> P[Predictor: ordered feature row]
    B --> P
    P --> Q{Probability decision}
    Q -->|Upper threshold| U[Long candidate]
    Q -->|Lower threshold| V[Short candidate]
    Q -->|Between thresholds| N[Neutral]
    U --> R[Cooldown and conflict checks]
    V --> R
    R --> E[Shared direction and entry gates]
    E --> H[Production execution service]
```

The boundary between an ML decision and an exchange order is explicit. No probability directly places an order. The public repository contains the decision path but excludes live exchange adapters and production startup wiring.

## Runtime data and inference

The production candle cache pages history, excludes still-forming candles, sorts and deduplicates opening timestamps, merges updates, and retains a bounded trailing window. The cache publishes its CSV with a temporary-file replacement and returns a copy under a process-local lock. Continuity gaps are logged; a failed refresh can leave stale data, so this is not a hard freshness guarantee. See [`core/candle_store.py`](../core/candle_store.py).

[`MLSignalService`](../ml_engine/ml_signal_service.py) lazily loads the predictor, reads the effective decision thresholds, requires at least 400 rows, suppresses repeated evaluation of the latest opening timestamp within the current process, computes the features, and submits the final row to `MLPredictor`. The duplicate timestamp is recorded before feature computation, so a failed evaluation is not retried for that same row in the running process. The signal price is the latest close; the signal time is the hourly candle's close time. Handled data/model errors and neutral probabilities produce no-trade decisions.

The predictor reads class 1 probability from `predict_proba` after requiring classes `[0, 1]`. With independently configurable thresholds $0<s<l<1$, the decision is LONG for $p\ge l$, SHORT for $p\le s$, and neutral otherwise. This is model output, not a calibrated guarantee of a future market event. Cooldown, same-engine same-direction conflict checks (when stacking is disabled), allowed direction and downstream entry gates are separate decisions. They do not change the probability itself.

## Bundle validation and model lifecycle

[`bundle.py`](../ml_engine/bundle.py) defines the metadata format. [`predictor.py`](../ml_engine/predictor.py) validates schema, symbol, timeframe, class labels and ordered feature names when model names are available. It selects columns in metadata order and rejects missing columns and NaN values (not a comprehensive finite-value validator). The loaded model and metadata references are swapped together under a lock. When the files' modification timestamps change, a reload is attempted; an invalid reload keeps the previous in-memory model and does not retry until file timestamps change again. Initial load failure prevents inference.

The binary and metadata are separate files; compatibility checks are not a cryptographic binding or proof of provenance. In production they are staged together with new ML entries disabled. The intended month and creation time are useful operational metadata, not hard expiry checks. [`MonthlyGuard`](../engines/monthly_guard.py) records the last observed calendar month in the market ledger and can disable new ML decisions at rollover, notifying the operator. Existing positions are managed independently. This is an operator-controlled model lifecycle, not automatic retraining. The guard observes cached control state before the runner refreshes it; a strict enforcement claim would be unwarranted.

## Implementation and testing map

| Source | Responsibility |
|---|---|
| [`features.py`](../ml_engine/features.py) | Feature math, higher-timeframe alignment, exact ordered model contract |
| [`train.py`](../ml_engine/train.py) | Data loading, vectorized labels, splits, evaluation and training |
| [`bundle.py`](../ml_engine/bundle.py), [`make_meta.py`](../ml_engine/make_meta.py) | Model export and metadata generation |
| [`predictor.py`](../ml_engine/predictor.py) | Compatibility validation, reload and prediction |
| [`ml_signal_service.py`](../ml_engine/ml_signal_service.py), [`monthly_guard.py`](../engines/monthly_guard.py) | Decision lifecycle, controls and operational integration |
| [`test_ml_model.py`](../tests/test_ml_model.py), [`training_reference.py`](../tests/fixtures/training_reference.py) | Independent numerical feature/target/split references and train-to-bundle tests |

The [verification record](verification.md) distinguishes checks executed in the review environment from tests included but not executed. The original 115-name feature schema was matched to the training reference, and synthetic CatBoost bundle and inference checks passed. No model performance, return, or profitability figures are inferred from these checks.
