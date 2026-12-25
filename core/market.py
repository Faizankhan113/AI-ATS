from __future__ import annotations
from typing import Optional
from core.control import Control
from core.config_loader import instance_id

class ScopedControl:

    def __init__(self, control: Control, symbol: str, primary_symbol: str):
        self._c = control
        self.symbol = symbol
        self._primary = (symbol == primary_symbol)

    def _key(self, engine_id: str) -> str:
        return instance_id(engine_id, self.symbol)

    def _legacy(self, engine_id: str) -> Optional[str]:
        return engine_id if self._primary else None

    def refresh(self) -> dict:
        return self._c.refresh()

    def engine_enabled(self, engine_id: str) -> bool:
        return self._c.engine_enabled(self._key(engine_id), self._legacy(engine_id))

    def overrides(self, engine_id: str) -> dict:
        return self._c.overrides(self._key(engine_id), self._legacy(engine_id))

    def entries_paused(self) -> bool:
        return self._c.entries_paused()

    def set_engine(self, engine_id: str, enabled: bool) -> None:
        self._c.set_engine(self._key(engine_id), enabled)

    def set_override(self, engine_id: str, key: str, value: float) -> None:
        self._c.set_override(self._key(engine_id), key, value)

    def clear_override(self, engine_id: str, key: str) -> None:
        self._c.clear_override(self._key(engine_id), key)
