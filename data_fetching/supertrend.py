from __future__ import annotations

import os
import sys
import tempfile
from typing import Optional
from pathlib import Path

import pandas as pd

ATR_PERIOD = 10
MULTIPLIER = 3
DEFAULT_KEEP_ROWS = 150
DEFAULT_CONTEXT_ROWS = 300
CANDLE_DIR = Path(__file__).resolve().parents[1] / "example-data" / "candles"


def _atomic_write_csv(df: pd.DataFrame, file_path: str | Path) -> None:
    directory = os.path.dirname(os.path.abspath(file_path)) or "."
    fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="") as f:
            df.to_csv(f, index=False)
        os.replace(tmp_path, file_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def compute_supertrend(df: pd.DataFrame, atr_period: int = ATR_PERIOD,
                        multiplier: float = MULTIPLIER) -> pd.DataFrame:
    if len(df) < atr_period + 1:
        raise ValueError(
            f"Need at least {atr_period + 1} rows to compute SuperTrend "
            f"(ATR period={atr_period}), got {len(df)}"
        )

    df = df.reset_index(drop=True).copy()
    high = df["high"].astype(float).to_numpy()
    low = df["low"].astype(float).to_numpy()
    close = df["close"].astype(float).to_numpy()
    n = len(df)

    prev_close = pd.Series(close).shift(1)
    tr = pd.concat([
        pd.Series(high) - pd.Series(low),
        (pd.Series(high) - prev_close).abs(),
        (pd.Series(low) - prev_close).abs(),
    ], axis=1).max(axis=1)
    tr.iloc[0] = high[0] - low[0]

    atr = pd.Series(index=range(n), dtype=float)
    atr.iloc[atr_period - 1] = tr.iloc[:atr_period].mean()
    for i in range(atr_period, n):
        atr.iloc[i] = (atr.iloc[i - 1] * (atr_period - 1) + tr.iloc[i]) / atr_period

    hl2 = (pd.Series(high) + pd.Series(low)) / 2.0
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    final_upper = [float("nan")] * n
    final_lower = [float("nan")] * n
    supertrend = [float("nan")] * n
    trend = [0] * n

    start = atr_period - 1
    final_upper[start] = basic_upper.iloc[start]
    final_lower[start] = basic_lower.iloc[start]
    trend[start] = 1 if close[start] > final_upper[start] else -1
    supertrend[start] = final_lower[start] if trend[start] == 1 else final_upper[start]

    for i in range(start + 1, n):
        bu, bl = basic_upper.iloc[i], basic_lower.iloc[i]
        prev_fu, prev_fl = final_upper[i - 1], final_lower[i - 1]
        prev_close_i = close[i - 1]

        final_upper[i] = bu if (bu < prev_fu or prev_close_i > prev_fu) else prev_fu
        final_lower[i] = bl if (bl > prev_fl or prev_close_i < prev_fl) else prev_fl

        prev_trend = trend[i - 1]
        if prev_trend == -1:
            if close[i] > final_upper[i]:
                trend[i] = 1
                supertrend[i] = final_lower[i]
            else:
                trend[i] = -1
                supertrend[i] = final_upper[i]
        else:
            if close[i] < final_lower[i]:
                trend[i] = -1
                supertrend[i] = final_upper[i]
            else:
                trend[i] = 1
                supertrend[i] = final_lower[i]

    df["supertrend_value"] = supertrend
    df["trend_direction"] = trend
    return df


def backfill_historical_supertrend(
    token: str,
    full_history_path: Optional[str | Path] = None,
    working_path: Optional[str | Path] = None,
    keep_rows: int = DEFAULT_KEEP_ROWS,
    atr_period: int = ATR_PERIOD,
    multiplier: float = MULTIPLIER,
) -> None:
    full_history_path = full_history_path or CANDLE_DIR / f"{token}_raw.csv"
    working_path = working_path or CANDLE_DIR / f"{token}_working.csv"

    df = pd.read_csv(full_history_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    computed = compute_supertrend(df, atr_period=atr_period, multiplier=multiplier)
    trimmed = computed.tail(keep_rows).reset_index(drop=True)
    _atomic_write_csv(trimmed, working_path)
    print(f"[{token}] BACKFILL complete -> wrote {len(trimmed)} rows to {working_path} "
          f"(computed over {len(df)} historical rows)")


def update_supertrend_incremental(
    token: str,
    full_history_path: Optional[str | Path] = None,
    working_path: Optional[str | Path] = None,
    context_rows: int = DEFAULT_CONTEXT_ROWS,
    keep_rows: int = DEFAULT_KEEP_ROWS,
    atr_period: int = ATR_PERIOD,
    multiplier: float = MULTIPLIER,
) -> None:
    full_history_path = full_history_path or CANDLE_DIR / f"{token}_raw.csv"
    working_path = working_path or CANDLE_DIR / f"{token}_working.csv"

    if not os.path.exists(working_path):
        raise FileNotFoundError(
            f"Working file '{working_path}' doesn't exist yet. This function "
            f"only EXTENDS an existing working file - it doesn't build one "
            f"from scratch. Run `python data_fetching/supertrend.py backfill` once first (from the repository root) "
            f"(or otherwise create '{working_path}' with columns "
            f"timestamp/open/high/low/close/volume/supertrend_value/"
            f"trend_direction already filled in for its historical rows)."
        )

    working_df = pd.read_csv(working_path)
    working_df["timestamp"] = pd.to_datetime(working_df["timestamp"])
    last_working_ts = working_df["timestamp"].max()

    full_df = pd.read_csv(full_history_path)
    full_df["timestamp"] = pd.to_datetime(full_df["timestamp"])

    window_df = full_df.tail(context_rows).reset_index(drop=True)
    computed = compute_supertrend(window_df, atr_period=atr_period, multiplier=multiplier)

    key = ["open", "high", "low", "close", "volume"]
    valid = computed[computed["trend_direction"] != 0]
    cmp = working_df.merge(valid[["timestamp"] + key], on="timestamp", how="inner", suffixes=("", "_c"))
    stale = pd.Series(False, index=cmp.index)
    for k in key:
        a, b = cmp[k].astype(float), cmp[k + "_c"].astype(float)
        stale |= (a - b).abs() > 1e-9 * b.abs().clip(lower=1.0)
    stale_ts = set(cmp.loc[stale, "timestamp"])
    if stale_ts:
        working_df = working_df[~working_df["timestamp"].isin(stale_ts)].reset_index(drop=True)
        print(f"[{token}] healed {len(stale_ts)} stale (non-final) row(s) in the working file")

    is_new = computed["timestamp"] > last_working_ts
    new_rows = computed[is_new | computed["timestamp"].isin(stale_ts)].reset_index(drop=True)
    if new_rows.empty:
        print(f"[{token}] no new candles since {last_working_ts} - nothing to update")
        return

    combined = pd.concat([working_df, new_rows], ignore_index=True)
    combined = combined.drop_duplicates(subset="timestamp", keep="last")
    combined = combined.sort_values("timestamp").reset_index(drop=True)
    trimmed = combined.tail(keep_rows).reset_index(drop=True)

    _atomic_write_csv(trimmed, working_path)
    print(f"[{token}] supertrend extended -> appended {len(new_rows)} new row(s), "
          f"working file now has {len(trimmed)} rows (latest={trimmed.iloc[-1]['timestamp']})")


if __name__ == "__main__":
    tokens = ["eth"]
    if len(sys.argv) > 1 and sys.argv[1] == "backfill":
        for token in tokens:
            backfill_historical_supertrend(token)
    else:
        for token in tokens:
            update_supertrend_incremental(token)
