from __future__ import annotations

from dataclasses import dataclass

from core.config_loader import EngineRules
from signal_engine.flip_detector import Direction


@dataclass(frozen=True)
class TpSl:
    tp_price: float
    sl_price: float
    tp_pct: float
    sl_pct: float
    avg_entry_price: float
    additions_filled: int


def compute_tp_sl(direction: Direction, avg_entry_price: float,
                  additions_filled: int, rules: EngineRules,
                  signal_price: float = None) -> TpSl:
    if rules.tp_sl_basis == "signal":
        if signal_price is None:
            raise ValueError("tp_sl_basis 'signal' needs the signal price")
        avg_entry_price = signal_price
    schedule = rules.tp_schedule_pct
    idx = min(additions_filled, len(schedule) - 1)
    tp_pct = schedule[idx]
    sl_pct = rules.sl_pct

    if direction == Direction.LONG:
        tp_price = avg_entry_price * (1 + tp_pct / 100.0)
        sl_price = avg_entry_price * (1 - sl_pct / 100.0)
    else:
        tp_price = avg_entry_price * (1 - tp_pct / 100.0)
        sl_price = avg_entry_price * (1 + sl_pct / 100.0)

    return TpSl(tp_price=tp_price, sl_price=sl_price, tp_pct=tp_pct, sl_pct=sl_pct,
                avg_entry_price=avg_entry_price, additions_filled=additions_filled)
