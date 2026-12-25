# Engineering decisions and trade-offs

This project combines mathematical strategy development with the less visible engineering work required to operate a stateful trading application. These are implementation choices, not claims of perfect reliability or market performance.

| Challenge | Design decision | Trade-off |
|---|---|---|
| Consistency between training and inference | Shared feature code, ordered feature names and independent numerical reference tests. | Indicator versions, warm-up and input continuity still matter. |
| Ambiguous OHLC targets | Skip candles touching both future barriers and use the first unambiguous touch. | Results depend on the chosen label policy; unresolved observations are excluded. |
| Temporal contamination across splits | Chronological validation and held-out months with a configurable label-horizon purge. | Hour-based purge assumes continuous candles. |
| Expensive repeated recursive calculations | Incremental ETH indicator computation using a trailing context, overlap correction and atomic working-file publication. | Full raw CSV still read; context convergence is not universal. |
| Independent strategies in a shared account | Market-local ledgers and engine-tagged order identifiers, with a common decision interface. | Shared process and exchange transport remain common failure domains. |
| Cancellation is not necessarily zero execution | Inspect terminal entry's executed quantity before handing it off to a position monitor. | A working partial fill can still exist before terminal handling. |
| Parameter changes during trade lifecycle | Snapshot effective rules with each position; derive protective prices from configured signal/fill basis. | Frozen rules do not remove the need for exchange confirmation and recovery. |
| Local and exchange state divergence | Periodic quantity and protective-reference reconciliation, entry holds on confirmed mismatches. | Exchange snapshots are not atomic; unavailable checks and partial state require attention. |
| Repeated exchange fill and fee records | Unique order/role fill keys and exchange trade IDs; recomputable linked fees. | Not full distributed idempotence; missing records make accounting provisional. |
| Backup of active WAL databases | SQLite online backup, integrity validation, independent retention and a nonblocking file lock. | Sequential local snapshots, not an off-site disaster-recovery system. |
| Privileged alerting | Run trusted protected copies rather than application-writable scripts. | Installation and update trust still require deliberate review. |

## Evidence of implementation

- The model feature contract, feature mathematics, training and inference code are published with the original reference calculations and synthetic tests.
- The ETH indicator, signal filter chain, pure risk calculations, engine runner, ledger and backup helper are published as selected implementation modules.
- The production order lifecycle and reconciliation are documented with selected code excerpts rather than a live exchange adapter.
- The private Web UI passed 99 tests on the deployed VM; the portfolio exposes no private control panel source or runtime data.

See the [verification record](verification.md) for measured checks, dependency limitations and the difference between an offline component test and end-to-end production behavior.
