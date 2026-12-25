from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

import pandas as pd

from core.config_loader import Config

logger = logging.getLogger("eth_supertrend_bot.csv_reader")


@dataclass(frozen=True)
class Candle:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    supertrend: float
    trend_direction: Optional[int] = None

    @property
    def is_green(self) -> bool:
        return self.close > self.open

    @property
    def is_red(self) -> bool:
        return self.close < self.open


class CsvReadError(Exception):
    pass


def read_latest_candles(config: Config) -> List[Candle]:
    cols = config.csv_columns
    try:
        df = pd.read_csv(config.csv_path)
    except FileNotFoundError as e:
        raise CsvReadError(f"CSV not found at {config.csv_path}") from e
    except pd.errors.EmptyDataError as e:
        raise CsvReadError(f"CSV at {config.csv_path} is empty") from e

    required = [cols.timestamp, cols.open, cols.high, cols.low,
                cols.close, cols.volume, cols.supertrend]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise CsvReadError(
            f"CSV at {config.csv_path} is missing expected column(s) {missing}. "
            f"Found columns: {list(df.columns)}. Check config.csv_columns mapping."
        )

    if df.empty:
        raise CsvReadError(f"CSV at {config.csv_path} has a header but no data rows")

    df = df.sort_values(by=cols.timestamp)
    tail = df.tail(max(config.csv_lookback_rows, 2))

    candles = []
    for _, row in tail.iterrows():
        trend_dir = None
        if cols.trend_direction and cols.trend_direction in df.columns:
            trend_dir = int(row[cols.trend_direction])
        candles.append(Candle(
            timestamp=pd.to_datetime(row[cols.timestamp], utc=True),
            open=float(row[cols.open]),
            high=float(row[cols.high]),
            low=float(row[cols.low]),
            close=float(row[cols.close]),
            volume=float(row[cols.volume]),
            supertrend=float(row[cols.supertrend]),
            trend_direction=trend_dir,
        ))
    return candles
