from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Callable

from core.alerts import Alerter
from core.config_loader import Config
from core.control import Control
from ledger.db import Ledger

logger = logging.getLogger("eth_supertrend_bot.monthly_guard")


class MonthlyGuard:
    def __init__(self, config: Config, control: Control, ledger: Ledger, alerter: Alerter,
                 now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self.control, self.ledger, self.alerter, self._now = control, ledger, alerter, now_fn
        self.symbol = config.symbol
        ml = config.engines.get("ml")
        self.active = bool(ml and ml.params.get("monthly_pause", True))

    def check(self) -> None:
        if not self.active:
            return
        month = self._now().strftime("%Y-%m")
        last = self.ledger.get_kv("ml_month")
        if last is None:
            self.ledger.set_kv("ml_month", month)
            return
        if month == last:
            return
        was_on = self.control.engine_enabled("ml")
        if was_on:
            self.control.set_engine("ml", False)
            self.control.refresh()
        self.ledger.set_kv("ml_month", month)
        inst = f"ml@{self.symbol}"
        self.alerter.send(
            f"New month {month}: ML signals are PAUSED{'' if was_on else ' (ML was already off)'}. "
            f"Load this month's model into this token's models folder, then turn ML back on "
            f"through authorized controls. Open ML trades keep running.", level="ALERT")
        logger.warning("monthly guard: %s paused for %s", inst, month)
