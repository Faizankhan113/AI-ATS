# AI-ATS | AI-Powered Autonomous Trading System

**Live project portal:** [ai-ats.faizankhan.tech](https://ai-ats.faizankhan.tech)

**Python 3.12.3 · CatBoost · Time-series engineering · SQLite · Azure · Linux/systemd**

An independently developed automated trading system deployed on Azure, combining a deterministic ETH Supertrend engine and a BTC machine learning engine. The project connects research and mathematical signal construction to the engineering needed for a long-running, stateful application: market data maintenance, independent strategy decisions, order lifecycle management, accounting, reconciliation, security and operational monitoring.

The BTC model was developed and tested through iterative research, spanning 115-feature construction, target engineering, chronological evaluation and the training-to-inference interface. The repository presents the actual mathematical implementation and selected production components, together with a complete technical architecture. It is a curated portfolio, not a live exchange-connected installation.

## Explore the deployed project

[**Open the live AI-ATS portal**](https://ai-ats.faizankhan.tech) to explore the system overview, aggregate live system metrics, architecture, machine learning research, engineering decisions and developer profile. The public portal is hosted on Azure and uses a separate, restricted service identity and read-only telemetry exports; it does not provide access to trading controls, private configuration or raw trading ledgers.

The deployed trading system currently operates on **Binance USD-M Futures Testnet**. Completed trade counts are testnet activity, not evidence of investment returns or live-capital performance.

## Engineering highlights

| Area | Implementation |
|---|---|
| Machine learning | 115 ordered inputs, completed 4h/day alignment, vectorized first-unambiguous-touch labels, chronological evaluation and CatBoost bundle validation |
| ETH strategy | Wilder ATR, recursive Supertrend, previous-band candle-body confirmation, bounded-context incremental computation and stateful signal filters |
| Multi-market execution | Shared decision interface, independent market contexts, tagged order identities, terminal-fill handoff and frozen position rules |
| Risk and accounting | Signal/fill-basis TP/SL and scale-in price calculations, per-market SQLite WAL ledgers, aggregate fill deduplication, linked fees and funding allocation |
| Reliability | Startup recovery, exchange reconciliation, validated online backups and operational alerts |
| Cloud and security | Azure Linux services, timed data jobs, protected alert execution, private authenticated operations panel and restricted runtime access |

## System architecture

```mermaid
flowchart TD
    A[Closed market candles] --> B[ETH raw history and Supertrend working file]
    A --> C[BTC rolling candle cache]
    B --> D[ETH signal service]
    C --> E[115-feature pipeline and CatBoost predictor]
    E --> F[ML signal service]
    D --> G[Market-scoped engine runners]
    F --> G
    G --> H[Direction and entry gates]
    H --> I[Execution and pending order tracking]
    I --> J[Position monitors and exit management]
    I --> K[(Market-local ledgers)]
    J --> K
    K --> L[Reconciliation and accounting]
    L --> H
    K --> M[Validated SQLite backups]
    G --> N[Status and structured events]
    K --> N
    N --> O[Private operations dashboard]
```

Both signal engines produce the same decision contract. They do not merge signals or submit orders directly. The production execution layer applies entry checks, tracks the individual order and position lifecycle and associates exchange events with local strategy records. Private exchange adapters and the production control panel are not published.

## Technical documentation

Start with the [system architecture](docs/architecture.md), then explore the implementations and design decisions below.

| Research and strategy | Systems and operations |
|---|---|
| [ML engine overview](docs/machine-learning.md) | [Execution and recovery](docs/execution-and-recovery.md) |
| [All 115 feature formulas](docs/ml-feature-engineering.md) | [Database design and accounting](docs/database-design.md) |
| [Target engineering, training and evaluation](docs/ml-training-and-evaluation.md) | [Security architecture](docs/security.md) |
| [ETH Supertrend mathematics and signal pipeline](docs/eth-engine.md) | [Azure infrastructure](docs/cloud-infrastructure.md) |
| [Engineering decisions and trade-offs](docs/engineering-decisions.md) | [Verification and evidence](docs/verification.md) |

## Repository layout

```text
ml_engine/           Feature mathematics, labels, training, model inference
signal_engine/       Closed-candle signal detection and filters
data_fetching/       Supertrend calculation and incremental maintenance
config/              Offline system-testing configuration
core/                Cache, controls, selected offline interfaces
engines/             Market-scoped evaluation and model lifecycle
execution/           Order identity; production lifecycle excerpts in docs
position_monitor/    Pure TP/SL and DCA calculations
ledger/              SQLite schema and accounting
funding/             Funding allocation
deploy/scripts/      Online backup implementation
tests/               Synthetic and independent reference checks
docs/                Architecture, mathematics and engineering evidence
```

See [repository scope](docs/source-scope.md) for the exact publication boundaries. Trained model artifacts, raw datasets, private settings, credentials, production trade data and private Web UI source are intentionally absent. Configuration and notification interfaces are adapted for offline component testing.

## Offline configuration

Follow the [setup and running guide](docs/setup-and-running.md) for environment setup, configuration, downloading public Binance USD-M futures candles, component execution, model training and the requirements for the complete private application.

[`config/config.example.yaml`](config/config.example.yaml) contains synthetic test settings for both markets. These values must not be used for actual trading on mainnet. The [configuration loader](core/demo_config.py) validates the YAML and resolves runtime paths within a caller-provided offline workspace (default: `example-data/` beneath the repository root). It does not load production configuration, connect to an exchange, or create runtime files.

The deployed environment uses Python 3.12.3. Both requirements files pin the direct dependencies to the exact versions recorded on that environment. Transitive dependencies are not locked; a fresh installation of these pins has not been verified.

```sh
python -m pip install -r requirements.txt
python -m pytest -q tests/test_configuration.py
```

The tests connect the example configuration to the ETH signal service, scoped control, runner and SQLite ledger using synthetic candles. The BTC configuration is validated; a complete two-market execution demonstration is not included.

The purpose of this repository is to demonstrate engineering and research implementation. It does not publish investment recommendations, model-performance claims or account returns.
