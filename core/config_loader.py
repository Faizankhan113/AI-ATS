from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any, Optional, Protocol

class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class CsvColumnsConfig:
    timestamp: str
    open: str
    high: str
    low: str
    close: str
    volume: str
    supertrend: str
    trend_direction: Optional[str] = None


@dataclass(frozen=True)
class TriggerConfig:
    mode: str
    buffer_minutes: float
    file_watch_poll_seconds: int


@dataclass(frozen=True)
class EngineRules:
    initial_size_usdt: float
    dca_addition_usdt: float
    dca_levels_pct: tuple
    tp_schedule_pct: tuple
    sl_pct: float
    entry_order_type: str
    entry_offset_pct: float
    tp_order_type: str
    tp_sl_basis: str
    allow_stacking: bool
    cooldown_hours: float
    cooldown_chain: bool
    directions: tuple

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("dca_levels_pct", "tp_schedule_pct", "directions"):
            d[k] = list(d[k])
        return d

    @staticmethod
    def from_dict(d: dict) -> "EngineRules":
        d = dict(d)
        for k in ("dca_levels_pct", "tp_schedule_pct", "directions"):
            d[k] = tuple(d[k])
        return EngineRules(**d)


@dataclass(frozen=True)
class CandlesConfig:
    path: str
    history_candles: int
    data_source: str


def validate_ml_thresholds(long_thr, short_thr) -> None:
    if long_thr is None or short_thr is None:
        return
    long_thr, short_thr = float(long_thr), float(short_thr)
    if not (0.0 < short_thr < long_thr < 1.0):
        raise ConfigError(f"ML thresholds must satisfy 0 < short_threshold < long_threshold < 1 "
                          f"(got short={short_thr}, long={long_thr})")


class Config(Protocol):
    symbol: str
    timeframe: str
    csv_path: str
    csv_columns: CsvColumnsConfig
    csv_lookback_rows: int
    trigger: TriggerConfig
    logging: Any
    engines: dict
    def engine(self, engine_id: str) -> Any: ...

def instance_id(engine_id: str, symbol: str) -> str:
    return f"{engine_id}@{symbol}" if symbol else engine_id
