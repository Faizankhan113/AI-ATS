from __future__ import annotations

import csv
import json
import logging
import logging as _stdlib_logging
import threading
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

EVENT_FIELDS = [
    "log_time_utc",
    "event_type",
    "direction",
    "signal_time_utc",
    "signal_price_p0",
    "cooldown_filter_passed",
    "position_conflict_filter_passed",
    "decision",
    "decision_reason",
    "order_id",
    "order_type",
    "order_status",
    "fill_price",
    "quantity",
    "dca_addition_index",
    "avg_entry_price",
    "tp_price",
    "sl_price",
    "close_reason",
    "close_price",
    "pnl_usdt",
    "position_id",
    "notes",
]


@dataclass
class LogEvent:
    event_type: str
    direction: Optional[str] = None
    signal_time_utc: Optional[str] = None
    signal_price_p0: Optional[float] = None
    cooldown_filter_passed: Optional[bool] = None
    position_conflict_filter_passed: Optional[bool] = None
    decision: Optional[str] = None
    decision_reason: Optional[str] = None
    order_id: Optional[str] = None
    order_type: Optional[str] = None
    order_status: Optional[str] = None
    fill_price: Optional[float] = None
    quantity: Optional[float] = None
    dca_addition_index: Optional[int] = None
    avg_entry_price: Optional[float] = None
    tp_price: Optional[float] = None
    sl_price: Optional[float] = None
    close_reason: Optional[str] = None
    close_price: Optional[float] = None
    pnl_usdt: Optional[float] = None
    position_id: Optional[str] = None
    notes: Optional[str] = None
    log_time_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class TradeLogger:

    def __init__(self, output_path: str, fmt: str = "csv", level: str = "INFO", tag: str = ""):
        self.tag = f"[{tag}] " if tag else ""
        self.output_dir = Path(output_path)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fmt = fmt
        self._lock = threading.Lock()

        suffix = "csv" if fmt == "csv" else "jsonl"
        self.file_path = self.output_dir / f"trade_log.{suffix}"

        if fmt == "csv" and not self.file_path.exists():
            with self.file_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=EVENT_FIELDS)
                writer.writeheader()

        self._console = logging.getLogger("eth_supertrend_bot")
        if not self._console.handlers:
            handler = _stdlib_logging.StreamHandler()
            handler.setFormatter(
                _stdlib_logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
            )
            self._console.addHandler(handler)
        self._console.setLevel(getattr(_stdlib_logging, level.upper(), _stdlib_logging.INFO))

    def log(self, event: LogEvent) -> None:
        with self._lock:
            if self.fmt == "csv":
                with self.file_path.open("a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=EVENT_FIELDS)
                    writer.writerow(asdict(event))
            else:
                with self.file_path.open("a") as f:
                    f.write(json.dumps(asdict(event)) + "\n")

        self._console.info(
            self.tag + "%s | dir=%s | decision=%s | reason=%s | price=%s | pos=%s | %s",
            event.event_type, event.direction, event.decision,
            event.decision_reason, event.fill_price or event.signal_price_p0,
            event.position_id, event.notes or "",
        )

    def signal_detected(self, direction: str, signal_time_utc: str, p0: float, notes: str = ""):
        self.log(LogEvent(
            event_type="SIGNAL_DETECTED", direction=direction,
            signal_time_utc=signal_time_utc, signal_price_p0=p0, notes=notes,
        ))

    def filter_result(self, direction: str, cooldown_ok: bool, conflict_ok: bool,
                       decision: str, reason: str, p0: Optional[float] = None):
        self.log(LogEvent(
            event_type="FILTER_RESULT", direction=direction,
            cooldown_filter_passed=cooldown_ok,
            position_conflict_filter_passed=conflict_ok,
            decision=decision, decision_reason=reason, signal_price_p0=p0,
        ))

    def error(self, notes: str, direction: Optional[str] = None,
              position_id: Optional[str] = None):
        self.log(LogEvent(event_type="ERROR", notes=notes, direction=direction,
                           position_id=position_id))
