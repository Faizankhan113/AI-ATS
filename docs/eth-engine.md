# ETH Supertrend engine

The signal pipeline combines recursive indicator calculation with deterministic entry decisions. The repository includes the actual indicator implementation, closed-candle reader, signal detection, cooldown and conflict filtering. Configuration values are supplied externally; live trade sizes, thresholds and operational paths are not published.

## Data preparation

The production pipeline retrieves hourly OHLCV, filters still-forming candles, and maintains a raw history and a smaller derived working file. The raw-candle normalization and rolling cache in `core/candle_store.py` demonstrate closed-candle filtering and incremental history management; the ETH-specific exchange fetcher is private. `data_fetching/supertrend.py` calculates true range, seeds ATR with a simple mean and applies Wilder smoothing. Basic bands are calculated around the high-low midpoint, then recursive final bands and trend state are updated one row at a time.

Recursive indicators depend on preceding rows. Rather than recalculating all history on every tick, the working-file updater recomputes a trailing context window, replaces stale overlapping rows, appends newer rows, removes duplicate timestamps and atomically publishes a trimmed working file. Context length affects convergence and should be evaluated against full-history calculations.

## Signal and filter chain

```mermaid
flowchart TD
    A[Read newest completed candle pair] --> B{New candle?}
    B -- No --> N[No decision to trade]
    B -- Yes --> C{Trend transition and body crosses previous band?}
    C -- No --> N
    C -- Yes --> D[Construct direction and signal price]
    D --> E{Cooldown passed?}
    E -- No --> N
    E -- Yes --> F{Same-engine same-direction open position?}
    F -- Yes --> N
    F -- No --> G[Return trade decision to runner]
    G --> H[Direction and entry checks]
```

The additional signal-confirmation threshold belongs to the **previous** candle's band. The new band represents the new trend and is not necessarily inside the signal candle body. Wick-only crossings do not qualify. A synthetic regression test exercises this difference using a new band far from the signal candle.

The signal service performs a closed-candle check using opening time plus interval. It suppresses repeated evaluation of the same latest candle within the running process. Cooldown state is stored in JSON and can survive restarts; its reference-update policy is configurable. The strict gap condition is greater than the configured duration, and the reference may advance before later filters reject a decision. Position conflicts are scoped to the same engine and direction in the local ledger rather than a global exchange position. The result is an intent, not an exchange fill.

## Shared execution implications

Actual order placement, exit protection, scale-in and reconciliation are handled by downstream services. Rules are frozen per position before entry placement, so later parameter changes do not retroactively change that position's rules. TP/SL and DCA price calculation modules are included with synthetic tests, but no private live strategy settings or order-submission transport are included.

## Engineering trade-offs

- The recursive window reduces computation, but it is not proof of convergence on arbitrary market histories.
- Same-candle deduplication is process-local; it is not durable exactly-once execution.
- Candle freshness, data completeness and exchange fill confirmation remain separate responsibilities.

See [execution and recovery](execution-and-recovery.md) for downstream behavior.

## Mathematical implementation

The indicator is calculated by [`compute_supertrend`](../data_fetching/supertrend.py), which returns a new frame with `supertrend_value` and `trend_direction`. For high $H_t$, low $L_t$, close $C_t$, period $n$ and multiplier $m$:

$$TR_t=\max(H_t-L_t,\lvert H_t-C_{t-1}\rvert,\lvert L_t-C_{t-1}\rvert).$$

At row zero, true range is high minus low. ATR is seeded at index $n-1$ with the mean of the first $n$ true ranges and updated using Wilder smoothing:

$$ATR_t=\frac{(n-1)ATR_{t-1}+TR_t}{n}.$$

With $M_t=(H_t+L_t)/2$, the basic bands are $U^b_t=M_t+mATR_t$ and $L^b_t=M_t-mATR_t$. Final bands are recursive:

$$U_t=\begin{cases}U^b_t& U^b_t<U_{t-1}\ \text{or}\ C_{t-1}>U_{t-1}\\U_{t-1}&\text{otherwise}\end{cases}$$

$$L_t^{f}=\begin{cases}L^b_t& L^b_t>L_{t-1}^{f}\ \text{or}\ C_{t-1}<L_{t-1}^{f}\\L_{t-1}^{f}&\text{otherwise.}\end{cases}$$

The recurrence seeds final bands from the basic bands on the first valid ATR row. In a previous downtrend, a close strictly above the current final upper band flips direction to +1; in an uptrend, a close strictly below the current final lower band flips to -1. Otherwise the trend remains unchanged. The emitted line is the final lower band for +1 and the final upper band for -1. Earlier uninitialized rows carry NaN and direction zero. This is a sequential recurrence, not an independent calculation on each row.

### Incremental calculation and publication

| Operation | Implementation |
|---|---|
| Historical initialization | Compute the entire supplied history, then retain the requested working tail. |
| Hourly update | Read raw CSV, recompute only the trailing context window. |
| Corrected candles | Compare overlapping valid OHLCV rows using a relative tolerance of $10^{-9}$ against a denominator floored at one; replace mismatches. |
| New candles | Append rows newer than the latest existing working timestamp. |
| Publication | Deduplicate timestamps, sort, trim, write a temporary file in the destination directory, then replace the working file. |

The published defaults are a 10-row ATR period, multiplier 3, 300 context rows and 150 retained working rows. These are implementation defaults, not a disclosure of the private live rule configuration. The full raw CSV is still read during incremental update, so the optimization bounds recursive computation rather than total input I/O. Rows whose raw OHLCV matches are retained even if recalculation would change their indicator values. A gap in history or an insufficient warm-up can produce a different trend; the bounded calculation is not a mathematical guarantee of equivalence for all histories.

### Body confirmation is separate from the indicator transition

The indicator's state transition uses the current recursive final band. The signal detector additionally requires the candle body to span the *previous emitted line*, a deliberate independent filter. With previous line $S_{t-1}$, the long condition is a down-to-up transition, a green candle and $O_t\le S_{t-1}\le C_t$. The short condition is an up-to-down transition, a red candle and $C_t\le S_{t-1}\le O_t$. A wick alone is insufficient. This distinction matters when the bands themselves move between candles.

For example, a synthetic downtrend line of 100, green candle open 99 / close 102, and new uptrend line of 95 satisfies the long body filter if the direction flips. A detector checking the new line of 95 would reject it. [`flip_detector.py`](../signal_engine/flip_detector.py) implements these predicates directly. The signal stores the candle's **opening timestamp** and close price; the opening timestamp is not the order time.

## Risk calculation contracts

A downstream accepted decision carries the reference signal price $p_0$. For a chosen basis $B$ (signal price or fill-weighted average), direction sign $s=+1$ for long and $s=-1$ for short, profit fraction $a$ and loss fraction $b$:

$$TP=B(1+sa),\qquad SL=B(1-sb).$$

The take-profit schedule selects a percentage by completed DCA count, clamped to its final index; the stop-loss percentage is fixed within the position's rules. For a scale-in level fraction $d_j$, the price is $p_0(1-sd_j)$. These are unrounded calculated prices. The placement layer handles exchange tick and lot constraints separately. See [`tp_sl_calculator.py`](../position_monitor/tp_sl_calculator.py) and [`dca_manager.py`](../position_monitor/dca_manager.py). The code does not establish that any resulting trade is profitable or that protective orders have executed.
