from __future__ import annotations

import json
import logging
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

logger = logging.getLogger("eth_supertrend_bot.control")


def _atomic_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


class Control:
    def __init__(self, path: str, engine_defaults: Optional[Dict[str, bool]] = None):
        self.path = Path(path)
        self.engine_defaults = engine_defaults or {}
        self.audit_path = self.path.with_name("control_audit.log")
        self._lock = threading.Lock()
        self._last: dict = {}
        self._first = True

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except FileNotFoundError:
            return {}
        except (json.JSONDecodeError, OSError) as e:
            logger.error("control file unreadable (%s) - keeping previous settings", e)
            return self._last

    def refresh(self) -> dict:
        with self._lock:
            cur = self._read()
            if cur != self._last:
                if not self._first:
                    self._audit(self._last, cur)
                self._last = cur
            self._first = False
            return cur

    def _audit(self, old: dict, new: dict) -> None:
        stamp = datetime.now(timezone.utc).isoformat()
        line = f"{stamp} control changed: {json.dumps(old, sort_keys=True)} -> {json.dumps(new, sort_keys=True)}\n"
        logger.warning(line.strip())
        try:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a") as f:
                f.write(line)
        except OSError as e:
            logger.error("could not write control audit log: %s", e)

    def engine_enabled(self, engine_id: str, legacy_id: Optional[str] = None) -> bool:
        with self._lock:
            engines = self._last.get("engines", {})
            entry = engines.get(engine_id, {})
            if "enabled" in entry:
                return bool(entry["enabled"])
            if legacy_id is not None and "enabled" in engines.get(legacy_id, {}):
                return bool(engines[legacy_id]["enabled"])
            return bool(self.engine_defaults.get(engine_id, True))

    def overrides(self, engine_id: str, legacy_id: Optional[str] = None) -> dict:
        with self._lock:
            engines = self._last.get("engines", {})
            if "overrides" in engines.get(engine_id, {}):
                return dict(engines[engine_id].get("overrides") or {})
            if legacy_id is not None:
                return dict(engines.get(legacy_id, {}).get("overrides", {}) or {})
            return {}

    def entries_paused(self) -> bool:
        with self._lock:
            return bool(self._last.get("entries_paused", False))

    def set_engine(self, engine_id: str, enabled: bool) -> None:
        data = self._read() or {}
        data.setdefault("engines", {}).setdefault(engine_id, {})["enabled"] = enabled
        _atomic_write(self.path, data)

    def set_override(self, engine_id: str, key: str, value: float) -> None:
        from core.overrides import ALL_KEYS
        if key not in ALL_KEYS:
            raise ValueError(f"unknown setting '{key}' (allowed: {', '.join(ALL_KEYS)})")
        data = self._read() or {}
        data.setdefault("engines", {}).setdefault(engine_id, {}).setdefault("overrides", {})[key] = value
        _atomic_write(self.path, data)

    def clear_override(self, engine_id: str, key: str) -> None:
        data = self._read() or {}
        data.get("engines", {}).get(engine_id, {}).get("overrides", {}).pop(key, None)
        _atomic_write(self.path, data)

    def set_paused(self, paused: bool) -> None:
        data = self._read() or {}
        data["entries_paused"] = paused
        _atomic_write(self.path, data)


class EntryGate:

    def __init__(self, control: Control):
        self.control = control
        self._hold_reason: str = ""
        self._lock = threading.Lock()

    def set_hold(self, reason: str) -> None:
        with self._lock:
            self._hold_reason = reason

    def clear_hold(self) -> None:
        self.set_hold("")

    def hold_reason(self) -> str:
        with self._lock:
            return self._hold_reason

    def allow(self) -> Tuple[bool, str]:
        if self.control.entries_paused():
            return False, "entries manually paused (control file)"
        reason = self.hold_reason()
        if reason:
            return False, f"entries held: {reason}"
        return True, ""
