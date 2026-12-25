from __future__ import annotations
import time
from typing import Optional

ENGINE_PREFIX = {"supertrend": "st", "ml": "ml"}

def client_order_id(engine_id: str, role: str, position_id: str) -> str:
    prefix = ENGINE_PREFIX.get(engine_id, engine_id[:4])
    return f"{prefix}-{role}-{position_id.replace('-', '')[:8]}-{int(time.time() * 1000) % 10**8}"


def engine_of_client_id(client_id: Optional[str]) -> Optional[str]:
    if not client_id:
        return None
    pre = client_id.split("-", 1)[0]
    for eid, p in ENGINE_PREFIX.items():
        if pre == p:
            return eid
    return None
