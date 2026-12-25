# Cloud infrastructure and operations

The trading system is deployed on an Azure Linux VM. It uses operating-system scheduling and process supervision rather than a distributed orchestration stack. The public source is deliberately not a fresh-install bundle.

## Deployment topology

| Responsibility | Implementation |
|---|---|
| Long-running trading process | systemd service, non-root application account, restart policy and failure notification hook. |
| ETH candle and indicator pipeline | Hourly oneshot systemd job and timer, scheduled near the hourly boundary. |
| Private operational dashboard | Separate authenticated web service, resource limits and restricted filesystem access. |
| Notifications | Timed journal scan and service failure hook; protected notification scripts. |
| Database backups | Daily scheduled unprivileged SQLite backup process for both markets. |
| Persistent storage | Market history, models, market ledgers, control/state snapshots, logs and backup files stored outside transient process state. |

The runtime data directory is logically distinct from the source tree; this is not a claim that a separate managed disk or off-site storage is deployed. Services use UTC scheduling conventions, and the application schedules signal evaluation after the hourly data job's intended start. A time offset is not a completion dependency: a slow or failed pipeline can leave stale input.

```mermaid
sequenceDiagram
    participant T as Hourly timer
    participant P as Data pipeline
    participant B as Trading service
    participant L as Ledger and status
    T->>P: Start near hourly close
    P->>P: Update closed candles and indicators
    P->>L: Publish working data
    Note over B: Independent hourly evaluation
    B->>L: Read market input and controls
    B->>B: Evaluate engines and entry gates
    B->>L: Record decisions and publish status
```

## Reliability choices

Restart policies support recovery after process failures, but process liveness alone does not prove healthy exchange connectivity or protection of every open position. A failed oneshot job must be distinguished from its active timer. Structured journals and market-local decision records support diagnosis. Backups are created via SQLite online snapshot rather than a raw database file copy. The production dual-market backup creation and integrity checks were verified; off-site restore and complete disaster recovery were not established by those checks.

Root-executed scripts were separated from application-writable code during a reviewed hardening change. The worker's filesystem access was checked from the application account, and the alert transport was tested without interrupting trading. This illustrates the separation of installation trust and runtime privileges.

The published backup module and component tests demonstrate the implementation without requiring Azure credentials or access to the actual VM. Production provisioning, network topology, endpoints, secrets and operational paths are not included. See [security](security.md), [database design](database-design.md) and [system architecture](architecture.md).
