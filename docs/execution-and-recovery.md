# Execution, positions and recovery

The exchange groups exposure by symbol and hedge side; the bot separately attributes entries, fills and positions to individual engines. Engine-tagged client order identifiers and local position identifiers connect exchange events to ledger records.

## Order lifecycle

```mermaid
stateDiagram-v2
    [*] --> PENDING: Eligible signal and entry request
    PENDING --> OPEN: Terminal entry with executed quantity
    PENDING --> CANCELLED: Terminal entry with no fill
    OPEN --> OPEN: Scale-in or partial exit
    OPEN --> CLOSED: Position quantity closed
    CANCELLED --> [*]
    CLOSED --> [*]
```

The execution service freezes rules in a pending ledger position, submits a limit order and monitors its outcome. A status indicating cancellation can still contain executed quantity; the terminal-entry handler inspects actual executed quantity and hands a filled position to its monitor. A lock and per-order finalization guard reduce duplicate processing in the running process; they do not turn local state changes and exchange operations into a distributed atomic transaction.

Position monitors use local recorded quantity, weighted average entry price and completed scale-in count. TP and SL are calculated using either signal price or the fill-based average, depending on frozen rules. Scale-in levels reference the original signal price. Protection and remaining orders are managed when fills and exits are observed. Conditional order IDs and actual executed order IDs are distinct, and exchange-confirmed execution determines accounting.

## Reconciliation and restart recovery

On startup the production system reads pending and open positions, attempts to resolve stored order references, attaches monitoring and runs reconciliation. Periodic reconciliation compares ledger exposure with exchange side quantity within a lot-step tolerance and checks recorded protective-order references. Confirmed discrepancies can hold new entries for the affected market; existing orders and position management are independent. Reconciliation is not an atomic exchange snapshot or proof of complete protection.

The ledger's order/role uniqueness prevents duplicate aggregate fill insertions when a matching ID is supplied. Imported trade records provide commission data. The funding allocation helper apportions booked amounts by exposure and explicitly marks approximate or unallocated cases. Local attribution and exchange accounting may differ when observed records are incomplete.

## Backup design

The included backup helper opens both source ledgers read-only and uses the SQLite online backup API. It validates required tables and integrity before publishing individual snapshots through atomic rename. A file lock prevents overlapping runs. Retention operates separately for each market. The two snapshots are sequential rather than one cross-market transaction; local backups are not off-site disaster recovery.

## Selected implementation excerpts

The following are representative production methods, shown for inspection rather than execution. Surrounding exchange wiring is private.

### Pending-entry finalization

```python
def _finalize_pending(self, key: Key, pending: PendingOrder, details) -> None:
    """The single place a pending entry's lifecycle ends (full fill, clean cancel,
    or a cancel that landed after a PARTIAL fill). Checks executed_qty rather than
    trusting status alone: a CANCELED order can still have executed quantity, and
    that is a real open position on Binance."""
    engine_id, direction, _slot = key
    with self._lock:
        if pending.order_id in self._finalized:
            return
        self._finalized.add(pending.order_id)
        current = self._pending.get(key)
        if current is not None and current.order_id == pending.order_id:
            self._pending.pop(key, None)
            self._teardown_watch(key)

    self.ledger.update_order_status(pending.order_id, details.status)
    if details.executed_qty > 0:
        fill_price = details.avg_price if details.avg_price > 0 else pending.p0
        row = self.ledger.get_position(pending.position_id)
        self.ledger.record_fill(pending.position_id, engine_id, direction.value, "ENTRY",
                                details.executed_qty, fill_price,
                                time_ms=details.update_time_ms or now_ms(),
                                order_id=pending.order_id, exchange_order_id=pending.order_id)
        self.ledger.update_position(pending.position_id, status="OPEN", opened_ms=now_ms())
        if details.status != "FILLED":
            logger.info("[%s] pending %s order %s ended as %s with %s already executed - "
                        "handing off the filled portion as its own position.",
                        engine_id, direction.value, pending.order_id, details.status,
                        details.executed_qty)
        self.trade_logger.log(LogEvent(
            event_type="ORDER_FILLED", direction=direction.value,
            order_id=pending.order_id, order_type="LIMIT", order_status=details.status,
            fill_price=fill_price, quantity=details.executed_qty,
            position_id=pending.position_id,
            notes=f"[{engine_id}] " + ("" if details.status == "FILLED"
                                       else f"partial fill recovered after {details.status}")))
        self.on_position_filled(FilledPosition(
            position_id=pending.position_id, engine_id=engine_id, direction=direction,
            p0=row.p0 if row else pending.p0, fill_price=fill_price,
            quantity=details.executed_qty,
            rules=row.rules if row else self.config.engines[engine_id].rules))
    else:
        self.ledger.update_position(pending.position_id, status="CANCELLED",
                                    closed_ms=now_ms(),
                                    close_reason=f"entry order {details.status}, nothing filled")
```

### Exposure and protection-reference comparison

```python
def _evaluate(self) -> ReconResult:
    exch_qty, live_ids = self._exchange_snapshot()
    tol = self.exchange_info.get_filters().quantity_step * 0.5
    res = ReconResult(ok=True, exchange_qty=exch_qty)
    for side in ("LONG", "SHORT"):
        led = self.ledger.side_qty(side)
        res.ledger_qty[side] = led
        if led > tol and exch_qty[side] <= tol:
            res.flat_sides.append(side)
        if abs(led - exch_qty[side]) > tol:
            res.issues.append(
                f"{side} quantity mismatch: ledger={led} (by engine "
                f"{self.ledger.qty_by_engine(side)}) vs Binance={exch_qty[side]}")
    for pos in self.ledger.list_positions(status="OPEN"):
        for label, oid in (("TP", pos.tp_order_id), ("SL", pos.sl_order_id)):
            if not oid or oid not in live_ids:
                res.issues.append(f"[{pos.engine}] {pos.direction} position {pos.position_id[:8]}: "
                                  f"{label} order {oid or 'missing'} is not resting on Binance")
    known = {r["order_id"] for r in self.ledger._all("SELECT order_id FROM orders")}
    for oid in sorted(live_ids - known):
        if oid not in self._warned_unknown:
            self._warned_unknown.add(oid)
            res.warnings.append(f"open order {oid} on Binance is not in the ledger")
    res.ok = not res.issues
    return res
```

## Engineering invariants and scope

| State boundary | Intended behavior |
|---|---|
| Decision to pending entry | Persist position identity and effective rules; eligible decision is not evidence of a fill. |
| Pending to terminal | Inspect recorded executed quantity, not status text alone; cancellation after a fill requires position handling. |
| Open position | Track aggregate fill quantity and weighted average; compute exits using frozen rules and verify actual exchange status. |
| Reconciliation | Compare market-side exposure and protective order references, not merely process liveness. |
| Restart | Reconstruct state from persisted order references and local ledger, then reattach monitoring. |

A working partial entry is not treated as terminal solely because some quantity has executed. Protection may not yet have been attached. A successful local record does not prove a subsequent exchange request succeeded, and an ambiguous exchange response does not prove it failed. The reference comparison checks existence of recorded protective orders, not their full quantity coverage. These are boundaries for reasoning about failures rather than claims of exactly-once exchange execution.

The pure price calculations and record ownership logic are available in [`position_monitor`](../position_monitor), [`execution/order_identifiers.py`](../execution/order_identifiers.py) and [`ledger/db.py`](../ledger/db.py). The [database design](database-design.md) explains accounting formulas and durability; the [engineering decisions](engineering-decisions.md) summarizes the principal design trade-offs. The live exchange adapters are deliberately withheld.
