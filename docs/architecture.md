# System architecture

## Component boundaries

```mermaid
flowchart LR
    subgraph Shared application
        T[Scheduler and controls]
        X[Exchange client]
        A[Alert transport]
    end
    subgraph ETH market
        S[Supertrend signal service] --> R1[Engine runner]
        R1 --> E1[Entry and execution]
        E1 --> P1[Position monitoring]
        P1 --> L1[(ETH ledger)]
        L1 --> Q1[Reconciliation]
        Q1 --> E1
    end
    subgraph BTC market
        C[Raw candle store] --> F[ML features and inference]
        F --> R2[Engine runner]
        R2 --> E2[Entry and execution]
        E2 --> P2[Position monitoring]
        P2 --> L2[(BTC ledger)]
        L2 --> Q2[Reconciliation]
        Q2 --> E2
    end
    T --> R1
    T --> R2
    X --> E1
    X --> E2
    X --> Q1
    X --> Q2
    Q1 --> A
    Q2 --> A
    L1 --> B[Backup process]
    L2 --> B
```

The production process instantiates a market context for each configured symbol. Each context owns its strategy engine, market-local cache and ledger, execution service, position monitors, and reconciliation logic. Shared scheduling, control storage and exchange transport reduce duplication. Market and engine exceptions are caught at evaluation boundaries, but the shared process and transport remain common failure domains.

The engine runner exposes a common `TradeDecision` contract for different strategies. It records accepted and rejected decisions, applies allowed-direction rules, and routes results to the owning market. Decisions and fills are distinct events. Runtime engine enable/disable and global entry pause affect new decisions or entry submission, not existing orders and position monitoring.

## Lifecycle

1. Initialize configuration and market contexts; validate connectivity, account and exchange constraints.
2. Recover pending entries and reattach monitors to open ledger positions. Compare local and exchange state.
3. Refresh controls and market inputs; schedule evaluation around completed hourly candles.
4. Evaluate the active signal engine, record its decision and apply entry gates.
5. Freeze effective rules in a pending position, submit a limit entry and monitor order status.
6. Hand executed quantity to a position monitor, manage protective exits and optional scale-in orders, record fills and close state.
7. Periodically import trade and funding data, reconcile exchange exposure against local accounting, publish status and maintain backups.

## Storage and accounting

| Ledger entity | Purpose |
|---|---|
| `positions` | Lifecycle, engine attribution, frozen rules and order references |
| `orders` | Exchange order IDs, roles and status |
| `fills` | Aggregate entry, scale-in and exit quantities |
| `trades` | Individual exchange executions and commissions |
| `funding_events`, `funding_allocations` | Funding records and allocated shares |
| `engine_signals`, `recon_log`, `kv` | Decisions, reconciliation results and small durable state |

SQLite WAL supports concurrent readers with a writer; local locks coordinate access. Fill uniqueness is based on order ID and role when available. Net local exposure is additions less exits; entry average is quantity weighted. Fee and funding attribution are based on observed records and are not guaranteed to represent full account equity or complete exchange history.

## Deployment and monitoring

```mermaid
flowchart TD
    VM[Azure Linux VM] --> Bot[Trading service]
    VM --> Data[Hourly market data job]
    VM --> Alert[Log and failure alerts]
    VM --> Backup[Daily backup job]
    VM --> Panel[Private authenticated web service]
    Bot --> Storage[(Persistent data storage)]
    Data --> Storage
    Backup --> Storage
    Storage --> Panel
    Alert --> Notify[Notification transport]
```

Systemd manages the bot, private dashboard and timed pipeline and alert jobs. Daily SQLite-aware backups retain separate snapshots by market. Root-executed notification helpers are separated from application-writable code. The authenticated operations dashboard uses a read-only database connection for history; the controlled entry-pause operation is a separate write path. It has password and TOTP authentication, CSRF checks and session restrictions. Its code and production endpoint are withheld.

Production paths, access details, strategy configuration and operating history are private.

## Control flow and component interfaces

The included [`EngineRunner`](../engines/runner.py) invokes the optional monthly guard, refreshes runtime controls, refreshes raw candles once when needed by an enabled engine, and evaluates each enabled engine behind its own exception boundary. It records accepted and rejected decisions and applies the direction allowlist. `MultiMarketRunner` collects decisions by symbol and catches market-level evaluation failures. Evaluation is sequential in this implementation; individual production order/position monitors handle asynchronous order state separately.

The [`TradeDecision`](../signal_engine/signal_service.py) contract carries `take_trade`, direction, reference price, reason, engine and symbol. The production execution service consumes eligible decisions only after additional checks. Separate entry and monitor lifecycles ensure that disabling an engine is a new-decision control, not an instruction to liquidate existing positions. Rules are stored with individual position records. This is not a distributed transaction across exchange and SQLite.

| Interface | Consumer | Publication |
|---|---|---|
| `CandleStore` | ML feature pipeline | Actual cache and injected fetch contract |
| Derived Supertrend CSV | ETH signal service | Actual computation, reader and filters |
| `TradeDecision` | Engine runner and execution | Actual decision/runner contract; downstream adapter withheld |
| `EngineRules` | Risk calculators and ledger | Selected offline configuration contract |
| `Ledger` | Execution, reconciliation, accounting, monitoring | Actual schema and selected accounting implementation |
| Notification interface | Engine and lifecycle handlers | Offline interface; production transport withheld |

Explore the detailed [ETH engine](eth-engine.md), [ML engine](machine-learning.md), [execution lifecycle](execution-and-recovery.md), [database design](database-design.md), [security boundaries](security.md) and [cloud deployment architecture](cloud-infrastructure.md).
