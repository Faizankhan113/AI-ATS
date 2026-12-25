# Database design and trade accounting

The production exchange exposes aggregate hedge-side exposure. The system needs a different unit of ownership: an individual strategy-managed position with its own entry, scale-in orders, protective exits, configuration snapshot and accounting history. Per-market SQLite databases provide that attribution without introducing a separate database server.

The actual implementation is in [`ledger/db.py`](../ledger/db.py); the pure funding calculation is in [`funding/allocation.py`](../funding/allocation.py). The diagrams describe logical relations; the SQL schema does not declare foreign-key constraints for these links.

```mermaid
erDiagram
    POSITIONS ||--o{ ORDERS : tracks
    POSITIONS ||--o{ FILLS : records
    ORDERS ||--o{ TRADES : links
    ORDERS ||--o{ FILLS : attributes
    FUNDING_EVENTS ||--o{ FUNDING_ALLOCATIONS : apportions
    POSITIONS {
        text position_id PK
        text engine
        text direction
        text status
        text rules_json
    }
    ORDERS {
        text order_id PK
        text position_id
        text role
        text status
    }
    FILLS {
        int fill_id PK
        text position_id
        text exchange_order_id
        real quantity
        real price
    }
    TRADES {
        text trade_id PK
        text order_id
        real commission
    }
    FUNDING_EVENTS {
        text tran_id PK
        text amount
        text status
    }
    FUNDING_ALLOCATIONS {
        text tran_id PK
        text engine PK
        text direction PK
        text share
    }
```

## Record identity and lifecycle

| Entity | Key and responsibility |
|---|---|
| `positions` | `position_id`; status, original signal price, frozen rules, order references and summarized P&L. |
| `orders` | Exchange order ID; entry, scale-in, TP or SL role and latest status. |
| `fills` | Local aggregate fill ID; unique non-null `(order_id, role)` prevents repeated aggregate insertion. Separate actual exchange order ID supports fee linkage. |
| `trades` | Exchange trade ID; individual executions, commissions and realized P&L. |
| `funding_events` | Funding transaction ID; amount and allocation status. |
| `funding_allocations` | `(tran_id, engine, direction)`; quantity and allocated decimal share. |
| `engine_signals`, `recon_log` | Timestamped decisions and recorded reconciliation outcomes. |
| `kv` | Small durable string state. |

All ledger timestamps are UTC epoch milliseconds. Relevant indexes support position status queries, order/position linkage, fill attribution by engine and time, and exchange trade linkage.

## Quantity, cost basis and local P&L

For recorded entry and DCA fills $A$ and exit fills $X$ of a position, the local quantity and weighted entry are:

$$Q=\sum_{i\in A}q_i-\sum_{j\in X}q_j,\qquad \bar P=\frac{\sum_{i\in A}q_ip_i}{\sum_{i\in A}q_i}.$$

`position_qty` rounds to eight decimal places. `position_avg_entry` uses all recorded adding fills and is not a FIFO lot-accounting system. For direction sign $s=+1$ long or $-1$ short, the recomputed local gross is $G=\sum_{j\in X}s(p_j-\bar P)q_j$. Net is gross minus the sum of linked fees, rounded to eight decimals. The fee-linker aggregates observed USDT commissions by actual exchange order ID and recomputes the fill fee. Missing fees count as zero in local net calculations; funding is separate. The recomputation updates stored fees/net P&L (net is persisted for closed positions) but does not rewrite the stored `realized_pnl` field. Local reporting and full exchange account P&L are not interchangeable.

## Funding attribution

For one hedge side, split booked payment $F$ in proportion to positive historical quantity: $F_i=Fq_i/\sum q_i$. With both sides held, theoretical signed funding is $T_i=-s_iq_iPr$, where $P$ is mark price and $r$ funding rate. If the theoretical sum is materially nonzero, the implementation scales each $T_i$ by $F/\sum T_i$. Missing inputs result in an explicit unallocated status; near-offsetting sides use theoretical amounts and an approximate status. Decimal shares are rounded toward zero to eight places and the remainder is assigned to the largest absolute share so their sum matches the booked amount rounded to eight places. Event and allocation insertion commits together in an explicit transaction.

## Concurrency, durability and backup

The ledger uses a single connection per instance, `check_same_thread=False`, a reentrant lock and WAL for disk databases. A read-only panel can read while the bot writes. Most operations autocommit independently; the lock and uniqueness indexes do not provide a transaction spanning the exchange and local database or guarantee exactly-once recovery. `synchronous=NORMAL` trades some power-loss durability for lower write overhead. SQLite online backup is used rather than copying the active main file alone. The backup implementation validates both database snapshots before publishing them, retains separate history per market and avoids overlapping backup runs. Individual files publish atomically; the pair is not a simultaneous cross-market snapshot.

See [execution and recovery](execution-and-recovery.md) and [verification](verification.md). The repository includes synthetic ledger and backup tests, not real trade records.
