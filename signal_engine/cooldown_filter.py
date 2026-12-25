from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger("eth_supertrend_bot.cooldown_filter")
DEFAULT_STATE_PATH = Path(__file__).resolve().parents[1] / "example-data" / "logs" / "eth" / "cooldown_state.json"


@dataclass
class CooldownResult:
    passed: bool
    last_reference_before_this_check: Optional[datetime]
    gap_hours: Optional[float]


class CooldownFilter:
    def __init__(self, cooldown_hours: float, state_path: str | Path = DEFAULT_STATE_PATH,
                 update_on_ignored: bool = True):
        self.cooldown_hours = cooldown_hours
        self.update_on_ignored = update_on_ignored
        self.state_path = Path(state_path)
        self._lock = threading.Lock()
        self._last_signal_time: Optional[datetime] = self._load_state()

    def _load_state(self) -> Optional[datetime]:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text())
                ts = data.get("last_signal_time")
                if ts:
                    return datetime.fromisoformat(ts)
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning("Could not parse cooldown state file, starting fresh: %s", e)
        return None

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps({
            "last_signal_time": self._last_signal_time.isoformat()
            if self._last_signal_time else None
        }))

    def check_and_update(self, new_signal_time: datetime) -> CooldownResult:
        if self.cooldown_hours <= 0:
            return CooldownResult(passed=True, gap_hours=None, last_reference_before_this_check=None)
        with self._lock:
            previous_reference = self._last_signal_time

            if previous_reference is None:
                passed = True
                gap_hours = None
            else:
                gap = new_signal_time - previous_reference
                gap_hours = gap.total_seconds() / 3600.0
                passed = gap_hours > self.cooldown_hours

            if passed or self.update_on_ignored:
                self._last_signal_time = new_signal_time
                self._save_state()

            return CooldownResult(
                passed=passed,
                last_reference_before_this_check=previous_reference,
                gap_hours=gap_hours,
            )
