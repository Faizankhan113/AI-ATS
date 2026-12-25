from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from core.candle_store import interval_ms
from core.config_loader import Config
from ledger.db import Ledger
from core.logger import TradeLogger
from signal_engine.cooldown_filter import CooldownFilter
from signal_engine.csv_reader import CsvReadError, read_latest_candles
from signal_engine.flip_detector import Direction, Signal, detect_latest_signal
from signal_engine.position_conflict import has_open_position_same_direction

logger = logging.getLogger("eth_supertrend_bot.signal_service")


@dataclass
class TradeDecision:
    take_trade: bool
    direction: Optional[Direction] = None
    p0: Optional[float] = None
    reason: str = ""
    source: str = "supertrend"
    symbol: Optional[str] = None


class SignalService:
    engine_id = "supertrend"
    needs_candles = False

    def __init__(self, config: Config, ledger: Ledger, trade_logger: TradeLogger, now_fn=None):
        self.config = config
        self._now = now_fn or (lambda: datetime.now(timezone.utc))
        self.ledger = ledger
        self.trade_logger = trade_logger
        self.rules = config.engine(self.engine_id).rules
        self.cooldown_filter = CooldownFilter(
            cooldown_hours=self.rules.cooldown_hours,
            state_path=str(Path_join(config.logging.output_path, "cooldown_state.json")),
            update_on_ignored=self.rules.cooldown_chain,
        )
        self._last_processed_candle_time = None

    def check_for_signal(self) -> TradeDecision:
        try:
            candles = read_latest_candles(self.config)
        except CsvReadError as e:
            self.trade_logger.error(f"CSV read failed: {e}")
            return TradeDecision(take_trade=False, reason=f"csv_error: {e}", source=self.engine_id)

        step = pd.Timedelta(milliseconds=interval_ms(self.config.timeframe))
        now = pd.Timestamp(self._now())
        if now.tzinfo is None:
            now = now.tz_localize("UTC")
        closed = [c for c in candles if c.timestamp + step <= now]
        if len(closed) < len(candles):
            logger.warning("Ignored %d still-forming candle row(s) in the CSV (newest %s) - the "
                           "pipeline should only write closed candles.",
                           len(candles) - len(closed), candles[-1].timestamp)
        if len(closed) < 2:
            return TradeDecision(take_trade=False, reason="not enough closed candles in the CSV",
                                 source=self.engine_id)
        candles = closed

        latest = candles[-1]
        if self._last_processed_candle_time == latest.timestamp:
            return TradeDecision(take_trade=False, reason="already processed this candle", source=self.engine_id)
        self._last_processed_candle_time = latest.timestamp

        signal: Optional[Signal] = detect_latest_signal(candles)
        if signal is None:
            return TradeDecision(take_trade=False, reason="no flip on latest candle", source=self.engine_id)

        self.trade_logger.signal_detected(
            direction=signal.direction.value,
            signal_time_utc=signal.signal_time.isoformat(),
            p0=signal.p0,
        )
        logger.info("Signal detected: %s @ P0=%s (candle close %s)",
                    signal.direction.value, signal.p0, signal.signal_time)

        cooldown_result = self.cooldown_filter.check_and_update(signal.signal_time)

        conflict_open = None
        if cooldown_result.passed:
            conflict_open = has_open_position_same_direction(
                self.ledger, self.engine_id, signal.direction
            )

        cooldown_ok = cooldown_result.passed
        conflict_ok = (conflict_open is False) if cooldown_ok else None

        if not cooldown_ok:
            reason = (
                f"cooldown filter: gap={cooldown_result.gap_hours:.3f}h <= "
                f"{self.rules.cooldown_hours}h since last signal"
                if cooldown_result.gap_hours is not None
                else "cooldown filter: first signal, should not fail"
            )
            decision = TradeDecision(take_trade=False, direction=signal.direction,
                                      p0=signal.p0, reason=reason, source=self.engine_id)
        elif conflict_open:
            reason = f"position conflict: {signal.direction.value} position already open"
            decision = TradeDecision(take_trade=False, direction=signal.direction,
                                      p0=signal.p0, reason=reason, source=self.engine_id)
        else:
            reason = "passed cooldown and position-conflict filters"
            decision = TradeDecision(take_trade=True, direction=signal.direction,
                                      p0=signal.p0, reason=reason, source=self.engine_id)

        self.trade_logger.filter_result(
            direction=signal.direction.value,
            cooldown_ok=cooldown_ok,
            conflict_ok=conflict_ok if conflict_ok is not None else False,
            decision="TakeTrade" if decision.take_trade else "DontTakeTrade",
            reason=decision.reason,
            p0=signal.p0,
        )
        return decision


def Path_join(*parts):
    from pathlib import Path
    p = Path(parts[0])
    for part in parts[1:]:
        p = p / part
    return p
