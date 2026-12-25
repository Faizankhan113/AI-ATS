from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from core.config_loader import EngineRules

logger = logging.getLogger("eth_supertrend_bot.ledger")

SCHEMA = """
CREATE TABLE IF NOT EXISTS positions (
    position_id      TEXT PRIMARY KEY,
    engine           TEXT NOT NULL,
    direction        TEXT NOT NULL,
    p0               REAL NOT NULL,
    status           TEXT NOT NULL,
    rules_json       TEXT NOT NULL,
    additions_filled INTEGER NOT NULL DEFAULT 0,
    entry_order_id   TEXT,
    tp_order_id      TEXT, tp_price REAL,
    sl_order_id      TEXT, sl_price REAL,
    dca_order_id     TEXT, dca_level_idx INTEGER,
    created_ms       INTEGER NOT NULL,
    opened_ms        INTEGER,
    closed_ms        INTEGER,
    close_reason     TEXT,
    close_price      REAL,
    realized_pnl     REAL,
    fees             REAL,
    net_pnl          REAL
);
CREATE INDEX IF NOT EXISTS ix_pos_status ON positions(status, engine, direction);

CREATE TABLE IF NOT EXISTS orders (
    order_id      TEXT PRIMARY KEY,
    client_id     TEXT,
    engine        TEXT NOT NULL,
    position_id   TEXT NOT NULL,
    role          TEXT NOT NULL,
    direction     TEXT NOT NULL,
    side          TEXT,
    order_type    TEXT,
    quantity      REAL,
    price         REAL,
    is_algo       INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL,
    created_ms    INTEGER NOT NULL,
    updated_ms    INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_orders_pos ON orders(position_id);

CREATE TABLE IF NOT EXISTS fills (
    fill_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    position_id  TEXT NOT NULL,
    engine       TEXT NOT NULL,
    direction    TEXT NOT NULL,
    role         TEXT NOT NULL,
    order_id     TEXT,
    exchange_order_id TEXT,
    quantity     REAL NOT NULL,
    price        REAL NOT NULL,
    time_ms      INTEGER NOT NULL,
    fee          REAL
);
CREATE INDEX IF NOT EXISTS ix_fills_xo ON fills(exchange_order_id);
CREATE INDEX IF NOT EXISTS ix_fills_eng ON fills(engine, direction, time_ms);
CREATE UNIQUE INDEX IF NOT EXISTS ux_fills_order ON fills(order_id, role) WHERE order_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS trades (
    trade_id        TEXT PRIMARY KEY,
    order_id        TEXT NOT NULL,
    side            TEXT, position_side TEXT,
    price           REAL NOT NULL,
    quantity        REAL NOT NULL,
    commission      REAL NOT NULL,
    commission_asset TEXT,
    realized_pnl    REAL,
    maker           INTEGER,
    time_ms         INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_trades_order ON trades(order_id);

CREATE TABLE IF NOT EXISTS funding_events (
    tran_id     TEXT PRIMARY KEY,
    time_ms     INTEGER NOT NULL,
    symbol      TEXT, asset TEXT,
    amount      TEXT NOT NULL,
    status      TEXT NOT NULL,
    detail      TEXT,
    created_ms  INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS funding_allocations (
    tran_id    TEXT NOT NULL,
    engine     TEXT NOT NULL,
    direction  TEXT NOT NULL,
    quantity   REAL NOT NULL,
    share      TEXT NOT NULL,
    PRIMARY KEY (tran_id, engine, direction)
);

CREATE TABLE IF NOT EXISTS engine_signals (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms       INTEGER NOT NULL,
    engine      TEXT NOT NULL,
    direction   TEXT,
    take_trade  INTEGER NOT NULL,
    reason      TEXT,
    p0          REAL,
    extra_json  TEXT
);
CREATE TABLE IF NOT EXISTS recon_log (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms     INTEGER NOT NULL,
    ok        INTEGER NOT NULL,
    summary   TEXT,
    detail    TEXT
);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
"""

ADDING_ROLES = ("ENTRY", "DCA")


def now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class PositionRow:
    position_id: str
    engine: str
    direction: str
    p0: float
    status: str
    rules: EngineRules
    additions_filled: int
    entry_order_id: Optional[str]
    tp_order_id: Optional[str]
    tp_price: Optional[float]
    sl_order_id: Optional[str]
    sl_price: Optional[float]
    dca_order_id: Optional[str]
    dca_level_idx: Optional[int]
    created_ms: int
    opened_ms: Optional[int]
    closed_ms: Optional[int]
    close_reason: Optional[str]
    close_price: Optional[float]
    realized_pnl: Optional[float]
    fees: Optional[float]
    net_pnl: Optional[float]


class Ledger:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        if path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)

    def _exec(self, sql: str, params: tuple = ()):
        with self._lock:
            return self._db.execute(sql, params)

    def _all(self, sql: str, params: tuple = ()) -> List[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    def _one(self, sql: str, params: tuple = ()):
        with self._lock:
            return self._db.execute(sql, params).fetchone()

    def create_position(self, position_id: str, engine: str, direction: str, p0: float,
                        rules: EngineRules, entry_order_id: Optional[str] = None,
                        status: str = "PENDING") -> None:
        self._exec(
            "INSERT OR REPLACE INTO positions (position_id, engine, direction, p0, status, "
            "rules_json, entry_order_id, created_ms) VALUES (?,?,?,?,?,?,?,?)",
            (position_id, engine, direction, p0, status, json.dumps(rules.to_dict()),
             entry_order_id, now_ms()))

    _UPDATABLE = {"status", "additions_filled", "entry_order_id", "tp_order_id", "tp_price",
                  "sl_order_id", "sl_price", "dca_order_id", "dca_level_idx", "opened_ms",
                  "closed_ms", "close_reason", "close_price", "realized_pnl", "p0", "fees", "net_pnl"}

    def update_position(self, position_id: str, **fields) -> None:
        bad = set(fields) - self._UPDATABLE
        if bad:
            raise ValueError(f"cannot update position fields {bad}")
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self._exec(f"UPDATE positions SET {cols} WHERE position_id=?",
                   tuple(fields.values()) + (position_id,))

    def _row_to_position(self, r: sqlite3.Row) -> PositionRow:
        d = dict(r)
        d["rules"] = EngineRules.from_dict(json.loads(d.pop("rules_json")))
        return PositionRow(**d)

    def get_position(self, position_id: str) -> Optional[PositionRow]:
        r = self._one("SELECT * FROM positions WHERE position_id=?", (position_id,))
        return self._row_to_position(r) if r else None

    def list_positions(self, status: Optional[str] = None, engine: Optional[str] = None,
                       direction: Optional[str] = None) -> List[PositionRow]:
        sql, params, where = "SELECT * FROM positions", [], []
        for col, val in (("status", status), ("engine", engine), ("direction", direction)):
            if val is not None:
                where.append(f"{col}=?")
                params.append(val)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_ms"
        return [self._row_to_position(r) for r in self._all(sql, tuple(params))]

    def has_open_position(self, engine: str, direction: str) -> bool:
        r = self._one("SELECT 1 FROM positions WHERE engine=? AND direction=? AND status='OPEN' "
                      "LIMIT 1", (engine, direction))
        return r is not None

    def record_order(self, order_id: str, engine: str, position_id: str, role: str,
                     direction: str, side: str, order_type: str, quantity: Optional[float],
                     price: Optional[float], is_algo: bool, client_id: Optional[str],
                     status: str = "NEW") -> None:
        t = now_ms()
        self._exec(
            "INSERT OR REPLACE INTO orders (order_id, client_id, engine, position_id, role, "
            "direction, side, order_type, quantity, price, is_algo, status, created_ms, "
            "updated_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (order_id, client_id, engine, position_id, role, direction, side, order_type,
             quantity, price, 1 if is_algo else 0, status, t, t))

    def update_order_status(self, order_id: str, status: str) -> None:
        self._exec("UPDATE orders SET status=?, updated_ms=? WHERE order_id=?",
                   (status, now_ms(), order_id))

    def active_orders(self) -> List[sqlite3.Row]:
        return self._all("SELECT * FROM orders WHERE status IN ('NEW','PARTIALLY_FILLED')")

    def get_order(self, order_id: str) -> Optional[sqlite3.Row]:
        return self._one("SELECT * FROM orders WHERE order_id=?", (order_id,))

    def record_fill(self, position_id: str, engine: str, direction: str, role: str,
                    quantity: float, price: float, time_ms: Optional[int] = None,
                    order_id: Optional[str] = None, fee: Optional[float] = None,
                    exchange_order_id: Optional[str] = None) -> bool:
        if role not in ("ENTRY", "DCA", "EXIT"):
            raise ValueError(f"bad fill role {role}")
        try:
            self._exec(
                "INSERT INTO fills (position_id, engine, direction, role, order_id, quantity, "
                "price, time_ms, fee, exchange_order_id) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (position_id, engine, direction, role, order_id, quantity, price,
                 time_ms or now_ms(), fee, exchange_order_id or order_id))
            return True
        except sqlite3.IntegrityError:
            return False

    def position_qty(self, position_id: str) -> float:
        r = self._one(
            "SELECT COALESCE(SUM(CASE WHEN role IN ('ENTRY','DCA') THEN quantity "
            "ELSE -quantity END), 0) AS q FROM fills WHERE position_id=?", (position_id,))
        return round(float(r["q"]), 8)

    def position_avg_entry(self, position_id: str) -> Optional[float]:
        r = self._one(
            "SELECT SUM(quantity*price) AS n, SUM(quantity) AS q FROM fills "
            "WHERE position_id=? AND role IN ('ENTRY','DCA')", (position_id,))
        if not r or not r["q"]:
            return None
        return float(r["n"]) / float(r["q"])

    def dca_fill_count(self, position_id: str) -> int:
        r = self._one("SELECT COUNT(*) AS n FROM fills WHERE position_id=? AND role='DCA'",
                      (position_id,))
        return int(r["n"])

    def close_position(self, position_id: str, reason: str, close_price: float,
                       realized_pnl: float) -> None:
        self.update_position(position_id, status="CLOSED", closed_ms=now_ms(),
                             close_reason=reason, close_price=close_price,
                             realized_pnl=realized_pnl)

    def record_trade(self, trade_id: str, order_id: str, side: str, position_side: str,
                     price: float, quantity: float, commission: float, commission_asset: str,
                     realized_pnl: Optional[float], maker: bool, time_ms: int) -> bool:
        try:
            self._exec(
                "INSERT INTO trades (trade_id, order_id, side, position_side, price, quantity, "
                "commission, commission_asset, realized_pnl, maker, time_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (trade_id, order_id, side, position_side, price, quantity, commission,
                 commission_asset, realized_pnl, 1 if maker else 0, time_ms))
            return True
        except sqlite3.IntegrityError:
            return False

    def last_trade_time(self) -> Optional[int]:
        r = self._one("SELECT MAX(time_ms) AS t FROM trades")
        return int(r["t"]) if r and r["t"] is not None else None

    def link_trade_fees(self) -> List[str]:
        changed = []
        for f in self._all("SELECT fill_id, position_id, exchange_order_id, fee FROM fills "
                           "WHERE exchange_order_id IS NOT NULL"):
            r = self._one("SELECT SUM(commission) AS c, COUNT(*) AS n FROM trades "
                          "WHERE order_id=? AND commission_asset='USDT'", (f["exchange_order_id"],))
            if r and r["n"]:
                fee = round(float(r["c"]), 8)
                if f["fee"] is None or abs(float(f["fee"]) - fee) > 1e-12:
                    self._exec("UPDATE fills SET fee=? WHERE fill_id=?", (fee, f["fill_id"]))
                    changed.append(f["position_id"])
        return sorted(set(changed))

    def recompute_position_pnl(self, position_id: str) -> Optional[float]:
        pos = self.get_position(position_id)
        avg = self.position_avg_entry(position_id)
        if pos is None or avg is None:
            return None
        sign = 1.0 if pos.direction == "LONG" else -1.0
        gross = sum(sign * (float(f["price"]) - avg) * float(f["quantity"])
                    for f in self._all("SELECT price, quantity FROM fills WHERE position_id=? "
                                       "AND role='EXIT'", (position_id,)))
        r = self._one("SELECT COALESCE(SUM(fee),0) AS fees, SUM(fee IS NULL) AS missing FROM fills "
                      "WHERE position_id=?", (position_id,))
        fees = round(float(r["fees"]), 8)
        net = round(gross - fees, 8)
        self.update_position(position_id, fees=fees, net_pnl=net if pos.status == "CLOSED" else None)
        return net

    def pnl_by_engine(self) -> Dict[str, dict]:
        out: Dict[str, dict] = {}
        for r in self._all("SELECT engine, COUNT(*) AS n, COALESCE(SUM(realized_pnl),0) AS gross, "
                           "COALESCE(SUM(fees),0) AS fees, COALESCE(SUM(net_pnl),0) AS net "
                           "FROM positions WHERE status='CLOSED' GROUP BY engine"):
            out[r["engine"]] = {"closed_trades": r["n"], "gross_pnl": round(r["gross"], 6),
                                "fees": round(r["fees"], 6), "net_pnl": round(r["net"], 6)}
        return out

    def qty_by_engine(self, direction: str, at_ms: Optional[int] = None) -> Dict[str, float]:
        sql = ("SELECT engine, SUM(CASE WHEN role IN ('ENTRY','DCA') THEN quantity "
               "ELSE -quantity END) AS q FROM fills WHERE direction=?")
        params: list = [direction]
        if at_ms is not None:
            sql += " AND time_ms<=?"
            params.append(at_ms)
        sql += " GROUP BY engine"
        out = {r["engine"]: round(float(r["q"]), 8) for r in self._all(sql, tuple(params))}
        return {e: q for e, q in out.items() if abs(q) > 1e-12}

    def side_qty(self, direction: str) -> float:
        return round(sum(self.qty_by_engine(direction).values()), 8)

    def funding_known(self, tran_id: str) -> bool:
        return self._one("SELECT 1 FROM funding_events WHERE tran_id=?", (tran_id,)) is not None

    def record_funding(self, tran_id: str, time_ms: int, symbol: str, asset: str, amount: str,
                       status: str, detail: str, allocations: List[dict]) -> None:
        with self._lock:
            self._db.execute("BEGIN")
            try:
                self._db.execute(
                    "INSERT INTO funding_events (tran_id, time_ms, symbol, asset, amount, "
                    "status, detail, created_ms) VALUES (?,?,?,?,?,?,?,?)",
                    (tran_id, time_ms, symbol, asset, amount, status, detail, now_ms()))
                for a in allocations:
                    self._db.execute(
                        "INSERT INTO funding_allocations (tran_id, engine, direction, quantity, "
                        "share) VALUES (?,?,?,?,?)",
                        (tran_id, a["engine"], a["direction"], a["quantity"], a["share"]))
                self._db.execute("COMMIT")
            except Exception:
                self._db.execute("ROLLBACK")
                raise

    def funding_by_engine(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for r in self._all("SELECT engine, share FROM funding_allocations"):
            out[r["engine"]] = out.get(r["engine"], 0.0) + float(r["share"])
        return out

    def record_signal(self, engine: str, direction: Optional[str], take_trade: bool,
                      reason: str, p0: Optional[float], extra: Optional[dict] = None) -> None:
        self._exec(
            "INSERT INTO engine_signals (ts_ms, engine, direction, take_trade, reason, p0, "
            "extra_json) VALUES (?,?,?,?,?,?,?)",
            (now_ms(), engine, direction, 1 if take_trade else 0, reason, p0,
             json.dumps(extra) if extra else None))

    def record_recon(self, ok: bool, summary: str, detail: str = "") -> None:
        self._exec("INSERT INTO recon_log (ts_ms, ok, summary, detail) VALUES (?,?,?,?)",
                   (now_ms(), 1 if ok else 0, summary, detail))

    def get_kv(self, key: str, default: Optional[str] = None) -> Optional[str]:
        r = self._one("SELECT v FROM kv WHERE k=?", (key,))
        return r["v"] if r else default

    def set_kv(self, key: str, value: str) -> None:
        self._exec("INSERT OR REPLACE INTO kv (k, v) VALUES (?,?)", (key, value))

    def close(self) -> None:
        with self._lock:
            self._db.close()
