# Verification and evidence

This repository demonstrates selected engineering components of a real deployed application. It is not a complete exchange-connected installation or a publication of live trading performance.

## Recorded production checks

| Area | Verified result | Scope |
|---|---|---|
| Private operations panel | 99 passed, 0 failed on the Azure VM | Existing tests for authentication, APIs, calculations, control requests, sessions and read-only ledger access; private source and suite withheld. |
| Alert execution permissions | Protected paths and application write-access checks passed | Log watcher completed successfully and test notification received; no induced bot failure. |
| Dual-market backups | Both live ledger snapshots passed SQLite integrity checks | Manual creation verified; complete restore and off-site recovery not established. |
| Reviewed source synchronization | 117/117 file hashes matched, 65 Python files compiled | Verified against the private review archive on the VM, not the smaller portfolio. |

## Offline portfolio tests

The offline suite recorded **31 passed, 1 skipped** (the numerical ML test module). All 42 Python files compiled successfully. Tests use generated inputs, temporary files and an independently trained toy CatBoost model. No exchange credentials, account data or network calls are required.

| Test family | What the executed tests establish |
|---|---|
| Path portability | Relocated source checkout (including spaces in its path), default configuration, Supertrend, cooldown persistence and both ledger backups from an unrelated working directory. |
| Offline configuration | Example YAML parsing, market scoping, rule validation, rejection of mainnet settings and workspace escapes, and ETH runner-to-ledger integration. |
| ETH signal detection | Previous-band confirmation, wick-only rejection, short transition, no transition. |
| Market data and indicator | Closed-candle filtering and incremental Supertrend behavior on synthetic data. |
| Signal state and runner | Cooldown persistence, closed-bar decisions, scoped controls and monthly guard behavior. |
| Position calculations | Frozen-rule TP/SL calculations and order identity. |
| Local accounting | Aggregate fill deduplication, weighted entry and funding-share conservation. |
| Backup | Both ledgers copied; missing second source prevents publication. |
| ML bundle | Real CatBoost toy-model export, load, prediction and compatibility behavior. |

The exact ordered 115-feature list matches the independent training reference; the documentation enumerates each feature once. This is a structural check, not a numerical parity result. The full ML reference suite is included and specifies tests for numerical feature parity, reference-asset behavior, rolling-window convergence, vectorized label equivalence, chronological splits, purge boundaries, training/export and model metadata checks. It was skipped because `pandas_ta` was not available in the review environment. See [feature engineering](ml-feature-engineering.md) and [training and evaluation](ml-training-and-evaluation.md) for the algorithms and test assumptions.

## Reproduce the available tests

From the repository root, in a separate Python 3.12.3 Linux environment:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-ml.txt
python -m pytest -q
```

Use `requirements.txt` for the base components; tests requiring optional ML libraries may skip. The numerical ML suite needs real `pandas_ta` and compatible library versions. Direct dependencies are pinned to versions recorded on the deployed Python 3.12.3 environment. The offline results above were recorded before pinning; a clean install and full test run under the exact pins have not been verified. Transitive dependencies are not locked. Review the actual test output rather than treating skipped tests as passed. No original datasets or trained production artifacts are needed for the synthetic tests.

## Interpretation

These checks demonstrate selected software behavior and recorded operational verification. They do not establish complete exchange integration, a security certification, full numerical ML parity in this environment, model generalization, or profitability. The original data and historical performance results are not published. See [source scope](source-scope.md) for the difference between the deployed application and this repository.
