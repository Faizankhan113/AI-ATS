from __future__ import annotations

from typing import List, Optional

from core.config_loader import EngineRules
from signal_engine.flip_detector import Direction

MAX_ADDITIONS = 4


def _dca_level_price(direction: Direction, p0: float, pct: float) -> float:
    return p0 * (1 - pct / 100.0) if direction == Direction.LONG else p0 * (1 + pct / 100.0)


def max_additions(rules: EngineRules) -> int:
    return min(len(rules.dca_levels_pct), MAX_ADDITIONS)


def dca_level_prices(direction: Direction, original_p0: float, rules: EngineRules) -> List[float]:
    return [_dca_level_price(direction, original_p0, pct)
            for pct in rules.dca_levels_pct[:MAX_ADDITIONS]]


def next_dca_level_idx(additions_filled: int, rules: EngineRules) -> Optional[int]:
    return additions_filled if additions_filled < max_additions(rules) else None
