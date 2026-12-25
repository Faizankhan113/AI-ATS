from __future__ import annotations

import logging

from ledger.db import Ledger
from signal_engine.flip_detector import Direction

logger = logging.getLogger("eth_supertrend_bot.position_conflict")


def has_open_position_same_direction(ledger: Ledger, engine_id: str, direction: Direction) -> bool:
    is_open = ledger.has_open_position(engine_id, direction.value)
    logger.info("[%s] position conflict check: %s side open=%s", engine_id, direction.value, is_open)
    return is_open
