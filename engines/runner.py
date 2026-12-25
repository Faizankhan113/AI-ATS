from __future__ import annotations

import logging
from typing import Dict, List, Optional, Protocol

from core.candle_store import CandleStore
from core.config_loader import Config
from core.control import Control
from core.logger import TradeLogger
from ledger.db import Ledger
from signal_engine.signal_service import TradeDecision

logger = logging.getLogger("eth_supertrend_bot.engine_runner")


class SignalEngine(Protocol):
    engine_id: str
    needs_candles: bool

    def check_for_signal(self) -> TradeDecision: ...


class EngineRunner:
    def __init__(self, config: Config, engines: Dict[str, SignalEngine], control: Control,
                 ledger: Ledger, trade_logger: TradeLogger,
                 candle_store: Optional[CandleStore] = None, guard=None):
        self.config = config
        self.engines = engines
        self.control = control
        self.ledger = ledger
        self.trade_logger = trade_logger
        self.candle_store = candle_store
        self.guard = guard
        self.last_decisions: Dict[str, dict] = {}

    def check_for_signals(self) -> List[TradeDecision]:
        if self.guard is not None:
            try:
                self.guard.check()
            except Exception:
                logger.exception("monthly guard failed")
        self.control.refresh()
        active = {eid: e for eid, e in self.engines.items() if self.control.engine_enabled(eid)}
        for eid in self.engines:
            if eid not in active:
                logger.info("[%s] engine is OFF (control file) - not called this tick", eid)

        if self.candle_store is not None and any(e.needs_candles for e in active.values()):
            try:
                self.candle_store.refresh()
            except Exception as e:
                logger.exception("candle store refresh failed")
                self.trade_logger.error(f"candle store refresh failed: {e}")

        decisions: List[TradeDecision] = []
        for eid, engine in active.items():
            try:
                d = engine.check_for_signal()
            except Exception as e:
                logger.exception("[%s] engine crashed this tick", eid)
                self.trade_logger.error(f"[{eid}] engine crashed: {e}")
                d = TradeDecision(take_trade=False, reason=f"engine error: {e}", source=eid)
            d.source = eid
            d.symbol = self.config.symbol
            allowed = self.config.engine(eid).rules.directions
            if d.take_trade and d.direction is not None and d.direction.value not in allowed:
                d = TradeDecision(take_trade=False, direction=d.direction, p0=d.p0, source=eid,
                                  symbol=self.config.symbol,
                                  reason=f"direction {d.direction.value} not enabled for this engine")
            self.ledger.record_signal(eid, d.direction.value if d.direction else None,
                                      d.take_trade, d.reason, d.p0)
            self.last_decisions[eid] = {
                "direction": d.direction.value if d.direction else None,
                "take_trade": d.take_trade, "reason": d.reason, "p0": d.p0}
            decisions.append(d)
        return decisions


class MultiMarketRunner:

    def __init__(self, runners: Dict[str, "EngineRunner"]):
        self.runners = runners

    def check_for_signals(self) -> List[TradeDecision]:
        out: List[TradeDecision] = []
        for symbol, runner in self.runners.items():
            try:
                out.extend(runner.check_for_signals())
            except Exception:
                logger.exception("[%s] market check failed this tick", symbol)
        return out
