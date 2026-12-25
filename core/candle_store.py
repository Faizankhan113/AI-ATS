from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

import pandas as pd

from core.config_loader import CandlesConfig, Config

logger = logging.getLogger("eth_supertrend_bot.candle_store")

_KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
               "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
_NUMERIC = ["open", "high", "low", "close", "volume", "quote_volume",
            "trades", "taker_buy_base", "taker_buy_quote"]
_UNITS = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}


def interval_ms(timeframe: str) -> int:
    return int(timeframe[:-1]) * _UNITS[timeframe[-1]]


def klines_to_frame(klines: list, now_ms: Optional[int] = None) -> pd.DataFrame:
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    if not klines:
        return pd.DataFrame(columns=_NUMERIC, index=pd.DatetimeIndex([], name="timestamp"))
    df = pd.DataFrame(klines, columns=_KLINE_COLS)
    df = df[df["close_time"].astype("int64") < now_ms]
    df["timestamp"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms")
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df[_NUMERIC] = df[_NUMERIC].astype(float)
    return df[_NUMERIC]


FetchPage = Callable[[Optional[int], Optional[int], int], list]


class CandleStore:
    def __init__(self, cfg: CandlesConfig, timeframe: str, fetch_page: FetchPage,
                 now_fn: Callable[[], float] = time.time):
        self.cfg = cfg
        self.step = interval_ms(timeframe)
        self.fetch_page = fetch_page
        self._now = now_fn
        self._lock = threading.Lock()
        self._df: pd.DataFrame = self._load_cache()

    def _load_cache(self) -> pd.DataFrame:
        p = Path(self.cfg.path)
        if not p.exists():
            return klines_to_frame([])
        try:
            df = pd.read_csv(p, index_col="timestamp", parse_dates=["timestamp"])
            return df[_NUMERIC].sort_index()
        except Exception as e:
            logger.warning("candle cache unreadable (%s) - will refetch", e)
            return klines_to_frame([])

    def _save_cache(self) -> None:
        p = Path(self.cfg.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        self._df.to_csv(tmp, index_label="timestamp")
        tmp.replace(p)

    def refresh(self) -> pd.DataFrame:
        with self._lock:
            now_ms = int(self._now() * 1000)
            want = self.cfg.history_candles
            have_last_ms = (int(self._df.index[-1].timestamp() * 1000)
                            if len(self._df) else None)
            gap = (((now_ms - have_last_ms) // self.step) if have_last_ms else None)
            if have_last_ms is None or gap > want - 50 or len(self._df) < min(want, 400):
                self._df = self._full_fetch(now_ms)
            else:
                new_rows: List[list] = []
                start = have_last_ms + self.step
                while True:
                    page = self.fetch_page(start, None, 1500)
                    if not page:
                        break
                    new_rows.extend(page)
                    if len(page) < 1500:
                        break
                    start = int(page[-1][0]) + self.step
                fresh = klines_to_frame(new_rows, now_ms)
                if len(fresh):
                    self._df = pd.concat([self._df, fresh])
                    self._df = self._df[~self._df.index.duplicated(keep="last")].sort_index()
            self._df = self._df.iloc[-want:]
            self._check_continuity()
            self._save_cache()
            return self._df.copy()

    def _full_fetch(self, now_ms: int) -> pd.DataFrame:
        pages, end_ms, got = [], None, 0
        while got < self.cfg.history_candles:
            page = self.fetch_page(None, end_ms, 1500)
            if not page:
                break
            pages.append(page)
            got += len(page)
            end_ms = int(page[0][0]) - 1
            if len(page) < 1500:
                break
        rows = [r for page in reversed(pages) for r in page]
        logger.info("candle store: full fetch of %d candles", len(rows))
        return klines_to_frame(rows, now_ms)

    def _check_continuity(self) -> None:
        if len(self._df) < 2:
            return
        gaps = self._df.index.to_series().diff().dropna()
        bad = gaps[gaps != pd.Timedelta(milliseconds=self.step)]
        if len(bad):
            logger.warning("candle store: %d gap(s) in history, first at %s - features that "
                           "span it may differ from training", len(bad), bad.index[0])

    def get(self, n: Optional[int] = None) -> pd.DataFrame:
        with self._lock:
            return (self._df if n is None else self._df.iloc[-n:]).copy()
