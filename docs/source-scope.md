# Repository scope

This repository is a curated engineering case study with actual implementation modules, selected production code excerpts, and synthetic tests. It is deliberately separate from the live application. The algorithms and selected accounting/decision logic come from the reviewed production source.

| Area | Included material |
|---|---|
| ETH | Supertrend computation, working-file maintenance, closed-candle reader, signal filters and scheduling. |
| ML | Six functional modules: feature engineering, training, model metadata, bundle management, prediction and decision service. The feature-set identifier is generalized consistently; the 115-feature contract and mathematical logic are retained. |
| Shared architecture | Engine runner, market-scoped control, monthly guard, cache, selected configuration contracts, an offline YAML loader and an offline alert interface. |
| Execution and position management | Order identifiers, pure price/scale-in calculations and selected production methods in the architecture documentation. |
| Accounting and backups | SQLite ledger, extracted funding allocation function and dual-ledger online backup helper using local example paths. |
| Tests | Synthetic and independent reference tests; no production credentials or live exchange calls. |

Offline adaptations remove the production configuration loader, exchange transport, notification delivery and startup wiring. These interfaces are not replacements for the production implementations. The published modules are not sufficient to place real orders. The full private operations Web UI is withheld; the documentation describes its engineering boundaries without exposing its implementation.

Private configuration, active model artifacts, raw datasets, runtime ledgers, secrets, access details, production incident history and setup instructions are excluded. The [example configuration](../config/config.example.yaml) is restricted to offline synthetic testing and is not the production schema or a recommendation for live trading. Examples and algorithm defaults in published code are not assertions about the exact private runtime configuration. See [architecture](architecture.md) for the complete system context and [verification](verification.md) for evidence and limits.

Publication terms have not yet been assigned by the owner. This draft is for review before release.
