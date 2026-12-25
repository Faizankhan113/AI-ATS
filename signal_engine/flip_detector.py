from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import List, Optional

from signal_engine.csv_reader import Candle


class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class Trend(int, Enum):
    UP = 1
    DOWN = -1


@dataclass(frozen=True)
class Signal:
    direction: Direction
    signal_time: datetime
    p0: float


def infer_trend(candle: Candle) -> Trend:
    if candle.trend_direction is not None:
        return Trend.UP if candle.trend_direction > 0 else Trend.DOWN
    return Trend.UP if candle.close > candle.supertrend else Trend.DOWN


def _body_crosses_up(prev_candle: Candle, candle: Candle) -> bool:
    threshold = prev_candle.supertrend
    lo, hi = min(candle.open, candle.close), max(candle.open, candle.close)
    return lo <= threshold <= hi and candle.close >= threshold and candle.open <= threshold


def _body_crosses_down(prev_candle: Candle, candle: Candle) -> bool:
    threshold = prev_candle.supertrend
    lo, hi = min(candle.open, candle.close), max(candle.open, candle.close)
    return lo <= threshold <= hi and candle.close <= threshold and candle.open >= threshold


def detect_flip(prev_candle: Candle, curr_candle: Candle) -> Optional[Signal]:
    prev_trend = infer_trend(prev_candle)
    curr_trend = infer_trend(curr_candle)

    if prev_trend == Trend.DOWN and curr_trend == Trend.UP:
        if curr_candle.is_green and _body_crosses_up(prev_candle, curr_candle):
            return Signal(direction=Direction.LONG, signal_time=curr_candle.timestamp,
                          p0=curr_candle.close)
        return None

    if prev_trend == Trend.UP and curr_trend == Trend.DOWN:
        if curr_candle.is_red and _body_crosses_down(prev_candle, curr_candle):
            return Signal(direction=Direction.SHORT, signal_time=curr_candle.timestamp,
                          p0=curr_candle.close)
        return None

    return None


def detect_latest_signal(candles: List[Candle]) -> Optional[Signal]:
    if len(candles) < 2:
        return None
    return detect_flip(candles[-2], candles[-1])
