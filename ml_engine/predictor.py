from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pandas as pd

from ml_engine.bundle import META_FILE, MODEL_FILE, read_meta

logger = logging.getLogger("eth_supertrend_bot.ml_predictor")


class ModelError(Exception):
    pass


@dataclass
class MLPrediction:
    p_up: float
    direction: Optional[str]
    long_threshold: float
    short_threshold: float
    model_month: str


class MLPredictor:
    def __init__(self, model_dir: str, symbol: str, interval: str):
        self.model_dir = Path(model_dir)
        self.symbol = symbol
        self.interval = interval
        self._lock = threading.Lock()
        self._model = None
        self._meta: Optional[dict] = None
        self._mtimes = (None, None)
        self._load(initial=True)

    def _current_mtimes(self):
        try:
            return ((self.model_dir / MODEL_FILE).stat().st_mtime,
                    (self.model_dir / META_FILE).stat().st_mtime)
        except OSError:
            return (None, None)

    def _load(self, initial: bool = False) -> None:
        from catboost import CatBoostClassifier
        mtimes = self._current_mtimes()
        try:
            if None in mtimes:
                raise ModelError(f"model bundle not found in {self.model_dir} "
                                 f"(need {MODEL_FILE} and {META_FILE})")
            meta = read_meta(str(self.model_dir))
            if meta["symbol"].upper() != self.symbol.upper():
                raise ModelError(f"bundle trained for {meta['symbol']}, bot trades {self.symbol}")
            if meta["interval"] != self.interval:
                raise ModelError(f"bundle interval {meta['interval']} != bot timeframe {self.interval}")
            model = CatBoostClassifier()
            model.load_model(str(self.model_dir / MODEL_FILE))
            names = list(model.feature_names_ or [])
            if names and names != list(meta["features"]):
                raise ModelError("meta.json feature list does not match the model's feature names")
            if list(model.classes_) != [0, 1]:
                raise ModelError(f"expected classes [0, 1], model has {list(model.classes_)}")
        except Exception as e:
            if initial:
                raise ModelError(str(e)) from e
            logger.error("ML bundle reload rejected, keeping previous model: %s", e)
            self._mtimes = mtimes
            return
        with self._lock:
            self._model, self._meta, self._mtimes = model, meta, mtimes
        logger.info("ML model loaded: month=%s features=%d created=%s",
                    meta.get("valid_for_month"), len(meta["features"]), meta["created_at"])

    def maybe_reload(self) -> None:
        if self._current_mtimes() != self._mtimes:
            logger.info("ML bundle files changed on disk - reloading")
            self._load()

    @property
    def features(self) -> List[str]:
        return list(self._meta["features"])

    def age_days(self) -> float:
        created = datetime.fromisoformat(self._meta["created_at"])
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - created).total_seconds() / 86400.0

    @property
    def meta(self) -> Optional[dict]:
        return self._meta

    def predict(self, feature_row: pd.DataFrame, long_threshold: float,
                short_threshold: float) -> MLPrediction:
        with self._lock:
            model, meta = self._model, self._meta
        cols = list(meta["features"])
        missing = [c for c in cols if c not in feature_row.columns]
        if missing:
            raise ModelError(f"live features missing: {missing[:5]}{'...' if len(missing) > 5 else ''}")
        x = feature_row[cols]
        if x.isna().any(axis=None):
            bad = [c for c in cols if x[c].isna().any()]
            raise ModelError(f"NaN in live features (not enough history?): {bad[:5]}")
        _p_down, p_up = (float(v) for v in model.predict_proba(x)[0])
        direction = ("LONG" if p_up >= long_threshold
                     else "SHORT" if p_up <= short_threshold else None)
        return MLPrediction(p_up=p_up, direction=direction, long_threshold=long_threshold,
                            short_threshold=short_threshold,
                            model_month=str(meta.get("valid_for_month", "?")))
