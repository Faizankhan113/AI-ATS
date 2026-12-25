# Setup and running guide

This guide describes how to install the published project, validate its configuration, run its connected components, calculate ETH Supertrend values, train and load a BTC model, and exercise the local ledger and backup system. All commands are for a separate offline workspace.

The deployed trading system includes additional private modules for application startup, live exchange transport, order execution, position monitoring, reconciliation and the operations Web UI. Those modules are not included in this repository. Consequently, the commands below run the published components and integration tests, not a continuously running exchange-connected trading service. There is no public `main.py` to launch the complete bot.

## 1. Prerequisites

- Linux (or WSL on Windows) and Python 3.12.3 (the interpreter version recorded on the deployed system). The backup implementation uses Unix file locking.
- Git, if cloning the repository, and Python's `venv` and `pip` modules.
- Enough local storage for any candle history, model artifacts and SQLite files you choose to generate.
- Internet access for installing dependencies; no exchange access or credentials are needed for the supplied tests.

On Ubuntu, install the Python 3.12 interpreter and its venv support if they are not already available through your distribution. Use Python 3.12.3 to match the recorded environment; verify the patch version before installing dependencies. Extract the source archive or clone the repository, then open a terminal in its root (the directory containing `README.md` and `requirements.txt`). Do not perform these steps inside a production installation.

## 2. Create a Python environment

```sh
python3.12 --version
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Install the optional ML requirements before running the full ML reference suite or training a model:

```sh
python -m pip install -r requirements-ml.txt
python -m pip check
```

The base requirements include NumPy, pandas, pytest and PyYAML. The ML requirements add CatBoost, pandas_ta and scikit-learn. Both files pin direct dependencies to the exact versions recorded on the Azure deployment with Python 3.12.3. Transitive dependencies are not locked. A clean installation of these exact pins has not yet been verified. If installation fails, inspect the resolver output and package availability before changing any pin; record any environment differences when reporting test results. Do not substitute a different indicator library and assume numerical parity. You can still run the base tests in a clean base-only environment.

## 3. Load the example configuration

The supplied [`config/config.example.yaml`](../config/config.example.yaml) contains synthetic settings, not production parameters. **Do not use these values for actual trading on mainnet.** Keep the `mode: offline` restriction. No API key or `.env` file is required.

The configuration describes hourly ETHUSDT and BTCUSDT markets, enabled engines, control state, candle and ledger paths, risk rules and the ML bundle directory. The published loader resolves its relative runtime paths beneath the supplied workspace and rejects unsupported modes, invalid rules and paths that escape the workspace. It does not fetch candles or create runtime files. With no arguments, `load_demo_config()` locates the example YAML and `example-data/` from the installed source directory rather than the current working directory. All YAML runtime paths are relative to that workspace; resolved absolute paths are computed locally, not stored in the configuration. Explicit paths passed to functions or command-line arguments retain their usual meaning (relative to the current working directory unless absolute). Run the guide commands from the repository root.

From the repository root:

```sh
mkdir -p example-data/candles example-data/ledgers example-data/backups
python - <<'PY'
from core.demo_config import load_demo_config

cfg = load_demo_config('config/config.example.yaml', 'example-data')
print(cfg.engine_defaults())
for symbol, market in cfg.markets.items():
    print(symbol, market.csv_path, market.ledger_path)
    print('Engines:', list(market.engines))
PY
```

Expected engine identifiers are `supertrend@ETHUSDT` and `ml@BTCUSDT`. All generated files in `example-data/` and model artifacts must remain local; the repository ignores these paths.

## 4. Run the supplied integration checks

```sh
python -m pytest -q tests/test_configuration.py
python -m pytest -q tests/test_offline_components.py
```

For a focused configuration-to-signal-to-ledger run:

```sh
python -m pytest -v tests/test_configuration.py::test_yaml_to_eth_runner_and_ledger
```

That test loads the example YAML, creates temporary closed-candle data, initializes a market-scoped runner and ledger, obtains an ETH LONG decision, disables that engine through the scoped control and verifies the recorded decision. No exchange order is submitted. Other tests exercise Supertrend updates, position calculations, accounting, model bundle inference and both-market backups.

With all ML requirements installed, run:

```sh
python -m pytest -q tests/test_ml_model.py
python -m pytest -q
```

The recorded review result was 31 passed with one numerical ML module skipped because pandas_ta was unavailable. CatBoost bundle inference was tested separately within the offline suite. A fresh installation should report its actual pass, fail and skip counts; a skipped module is not a pass. See [verification](verification.md) for test scope.

## 5. Download real Binance candle history

Use public **USDⓈ-M futures** contract-price klines for ETHUSDT and BTCUSDT, not spot, mark-price or index-price candles. Public market-data requests do not require an account or API key. See Binance's [Kline/Candlestick Data reference](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Kline-Candlestick-Data) and [public historical data archive](https://github.com/binance/binance-public-data). Use these services only where available and permitted. If access is restricted, stop rather than bypassing restrictions. The historical archive is another official source of monthly and daily USD-M futures files with checksums.

From the repository root, activate the environment in Section 2 and run the following command. It downloads 60 days of ETH and 730 days of BTC hourly history, ending with the latest completed hour according to Binance server time. These are example history lengths; the resulting data is not the original training dataset. Adjust the lengths for your research.

```sh
python - <<'PY'
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from core.demo_config import load_demo_config

BASE = 'https://fapi.binance.com'
HOUR = 3_600_000


def get(path, **params):
    url = BASE + path
    if params:
        url += '?' + urlencode(params)
    with urlopen(url, timeout=30) as response:
        return json.load(response)


cfg = load_demo_config()
end = int(get('/fapi/v1/time')['serverTime']) // HOUR * HOUR
columns = ['open_time', 'open', 'high', 'low', 'close', 'volume',
           'close_time', 'quote_volume', 'trades', 'taker_buy_base',
           'taker_buy_quote', 'ignore']
values = ['open', 'high', 'low', 'close', 'volume', 'quote_volume',
          'trades', 'taker_buy_base', 'taker_buy_quote']

for symbol, days in [('ETHUSDT', 60), ('BTCUSDT', 730)]:
    cursor = end - days * 24 * HOUR
    rows = []
    while cursor < end:
        stop = min(cursor + 1000 * HOUR, end)
        batch = get('/fapi/v1/klines', symbol=symbol, interval='1h',
                    startTime=cursor, endTime=stop - 1, limit=1000)
        if not isinstance(batch, list) or not batch:
            raise RuntimeError(f'{symbol}: empty or invalid response')
        if [int(row[0]) for row in batch] != list(range(cursor, stop, HOUR)):
            raise RuntimeError(f'{symbol}: missing, duplicate or unexpected hours')
        if any(int(row[6]) != int(row[0]) + HOUR - 1 for row in batch):
            raise RuntimeError(f'{symbol}: unexpected close time')
        rows.extend(batch)
        cursor = stop
        time.sleep(0.25)

    df = pd.DataFrame(rows, columns=columns)
    df['timestamp'] = pd.to_datetime(df['open_time'], unit='ms', utc=True).dt.tz_localize(None)
    df[values] = df[values].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(df[values].to_numpy()).all():
        raise ValueError(f'{symbol}: non-finite values')
    if ((df[['open', 'high', 'low', 'close']] <= 0).any().any()
        or (df[['volume', 'quote_volume', 'trades', 'taker_buy_base', 'taker_buy_quote']] < 0).any().any()
        or (df['high'] < df[['open', 'close', 'low']].max(axis=1)).any()
        or (df['low'] > df[['open', 'close']].min(axis=1)).any()):
        raise ValueError(f'{symbol}: invalid OHLCV values')
    path = Path(cfg.markets[symbol].candles.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.csv.tmp')
    df[['timestamp'] + values].to_csv(temporary, index=False)
    temporary.replace(path)
    print(symbol, len(df), df['timestamp'].iloc[0], df['timestamp'].iloc[-1], path)
PY
```

This is a one-time historical download, not a continuously running data pipeline. The command requests pages of at most 1,000 candles, validates every expected hour and close time, and replaces each market's local raw CSV only after validation. Existing raw CSVs are overwritten; preserve them first if needed. The markets are saved separately, not in one atomic transaction. On a network or API error, the command stops. Respect rate limits and any Retry-After header before retrying. No account or order endpoint is called.

| Output relative to the repository root | Purpose |
|---|---|
| `example-data/candles/eth_raw.csv` | Closed ETHUSDT hourly futures candles |
| `example-data/candles/btc_raw.csv` | Closed BTCUSDT hourly futures candles |

The timestamp is the candle **open time in UTC**, stored without timezone metadata for the training CLI's month comparisons. The files contain OHLCV plus `quote_volume`, `trades`, `taker_buy_base` and `taker_buy_quote`. Preserve all four additional fields for the full 115-feature BTC pipeline: basic OHLCV alone does not supply its order-flow features. ETH backfill needs `timestamp` and OHLCV. Other downloaded data must be converted to the same named columns, ordered by UTC open time, checked for duplicates and missing hours, and restricted to closed candles. Keep all downloaded data outside Git.

The default ML split reserves 12 months for validation and also needs earlier training history, sufficient feature warmup and the label horizon. Adequate class coverage and successful feature generation must still be checked. See [ML training and evaluation](ml-training-and-evaluation.md). The example YAML remains in offline mode: the download supplies local CSVs rather than enabling exchange connectivity inside the application.

## 6. Calculate ETH Supertrend

Once `eth_raw.csv` is available, use the actual backfill function and the configured file paths:

```sh
python - <<'PY'
from core.demo_config import load_demo_config
from data_fetching.supertrend import backfill_historical_supertrend

cfg = load_demo_config('config/config.example.yaml', 'example-data')
eth = cfg.markets['ETHUSDT']
backfill_historical_supertrend('eth',
    full_history_path=eth.candles.path,
    working_path=eth.csv_path)
PY
```

The working file contains the recent candles with `supertrend_value` and `trend_direction`. The backfill uses the implementation's indicator defaults, not a separately published production tuning profile. Inspect the final rows with `tail -n 5 example-data/candles/eth_working.csv`.

After appending additional **closed** candles to the raw CSV, update the working file:

```sh
python - <<'PY'
from core.demo_config import load_demo_config
from data_fetching.supertrend import update_supertrend_incremental

cfg = load_demo_config('config/config.example.yaml', 'example-data')
eth = cfg.markets['ETHUSDT']
update_supertrend_incremental('eth',
    full_history_path=eth.candles.path,
    working_path=eth.csv_path)
PY
```

The incremental function requires an existing working file. Without explicit file arguments, the Supertrend functions use `example-data/candles/<token>_raw.csv` and `example-data/candles/<token>_working.csv` beneath the source root. From that root, `python data_fetching/supertrend.py backfill` and `python data_fetching/supertrend.py` use the ETH defaults. The default standalone cooldown path is `example-data/logs/eth/cooldown_state.json`; configured services use their market log directories. See [ETH engine](eth-engine.md) for the recurrence, overlap handling and signal conditions. These computations do not start the hourly scheduler or submit trades.

## 7. Train and load a BTC model (optional)

Install the ML dependencies and use the BTC futures CSV from Section 5, including the four order-flow fields. The original trained model is private; the following creates a new local artifact from your data for software evaluation. It does not reproduce the original model or establish its performance.

Inspect the actual training interface:

```sh
python -m ml_engine.train --help
```

For an initial local training run, reduce the iteration count and validation window to check the pipeline. The following uses illustrative training options, not production settings:

```sh
python -m ml_engine.train \
  --csv example-data/candles/btc_raw.csv \
  --symbol BTCUSDT --interval 1h \
  --feature-set model_features \
  --val-months 1 --iterations 100 \
  --out example-data/models/demo_btc
```

The training command requires at least 1,000 labeled training rows and 100 labeled validation rows after filtering and purging, with appropriate class coverage. More data may be necessary. For meaningful out-of-sample evaluation use a deliberate chronological test month and suitable validation window as explained in the [training guide](ml-training-and-evaluation.md). A small smoke run is not a model quality assessment.

A successful export produces `model.cbm` and `meta.json`, and the trainer runs its own predictor consistency check. The output directory matches the example YAML's `model_dir` relative to the workspace. To load the local bundle and score the most recent supplied closed candle:

```sh
python - <<'PY'
from core.demo_config import load_demo_config
from ml_engine.train import load_candles
from ml_engine.features import build_all_features
from ml_engine.predictor import MLPredictor

cfg = load_demo_config('config/config.example.yaml', 'example-data')
btc = cfg.markets['BTCUSDT']
params = btc.engine('ml').params
raw = load_candles(btc.candles.path)
features = build_all_features(raw)
predictor = MLPredictor(params['model_dir'], btc.symbol, btc.timeframe)
result = predictor.predict(features.iloc[[-1]],
    params['long_threshold'], params['short_threshold'])
print(result)
PY
```

The predictor validates the symbol, interval, model class ordering and feature contract. Missing inputs or NaN features cause an error; supply adequate history rather than silently filling missing features. A returned direction or probability is a model output only, not a trade instruction. The script above scores a historical row directly; it does not exercise the monthly runtime guard or the full signal scheduler. See [ML engine](machine-learning.md).

## 8. Initialize local ledgers and test backups

The integration tests already use temporary SQLite databases. To inspect the actual schema and run the backup helper manually against a fresh local workspace, initialize one ledger per market:

```sh
python - <<'PY'
from pathlib import Path
from core.demo_config import load_demo_config
from ledger.db import Ledger

cfg = load_demo_config('config/config.example.yaml', 'example-data')
for market in cfg.markets.values():
    path = Path(market.ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(str(path))
    ledger.close()
    print('Ledger ready:', path)
PY
python deploy/scripts/backup_ledger.py --no-prune
```

This uses the helper's source-root-relative default directories (`example-data/ledgers/` and `example-data/backups/`) regardless of the current working directory, and preserves existing snapshots. It will refuse missing source ledgers and validates both copies before publishing them. On the first run the ledgers may be empty of trading records; the schema exists but this is not proof of executed trades. For the test that checks recorded data and backup behavior, run `python -m pytest -v tests/test_offline_components.py::test_two_ledger_backup`.

Inspect `example-data/backups/` for the two snapshots. See [database design](database-design.md) for accounting and independent retention. Do not point the offline backup helper at production databases.

## 9. Full application deployment requirements

The production architecture is documented in [system architecture](architecture.md), [execution and recovery](execution-and-recovery.md) and [cloud infrastructure](cloud-infrastructure.md). Running the complete deployed application requires material outside the portfolio:

| Requirement | Why it is needed |
|---|---|
| Private application entry point and exchange adapter | Initialize services and connect exchange market/account/order interfaces. |
| Execution, monitoring and reconciliation implementations | Track live order and position state and recover after failures. |
| Private production configuration and operator-managed credentials | Configure authorized market/account access, validated risk settings and runtime paths. The public YAML is not a production configuration schema. |
| Approved candle history and a compatible validated model bundle | Supply the inputs and artifact for real signal evaluation. |
| Private Web UI and status publishing layer | Provide authenticated operational monitoring and controls. |
| Host provisioning, service units, scheduler and protected secrets | Supervise processes, isolate privileges and coordinate data, alerts and backups. |

With authorized access to those components, the intended setup sequence is: prepare a separate test environment and protected runtime storage; install the full application's dependencies; validate its private configuration and model; initialize market data and ledgers; connect its startup, execution and reconciliation services; verify recovery and entry gates in an isolated test environment; install and validate supervision, alerts and backups. The exact production installation commands are deliberately not distributed here. The portfolio cannot be converted into a live bot just by adding credentials, changing the example mode, or installing a missing package.

For the published project, the supported verification path is Sections 1–4, followed by the optional component exercises in Sections 5–8. No separate simulator or duplicate trading application is required to inspect the implementation and reproduce these checks.
