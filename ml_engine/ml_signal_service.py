from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from core.alerts import Alerter
from core.config_loader import Config
from core.control import Control
from core.logger import TradeLogger
from core.overrides import effective_thresholds
from ledger.db import Ledger
from ml_engine.features import build_all_features
from ml_engine.predictor import MLPredictor, ModelError
from signal_engine.cooldown_filter import CooldownFilter
from signal_engine.flip_detector import Direction
from signal_engine.position_conflict import has_open_position_same_direction
from signal_engine.signal_service import TradeDecision

logger = logging.getLogger("eth_supertrend_bot.ml_signal_service")
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "example-data" / "models" / "demo_btc"


class MLSignalService:
    engine_id = "ml"
    needs_candles = True

    def __init__(self, config: Config, ledger: Ledger, trade_logger: TradeLogger,
                 get_candles: Callable[[], pd.DataFrame], control: Control, alerter: Alerter,
                 predictor_factory: Optional[Callable[[], MLPredictor]] = None):
        self.config = config
        self.ledger = ledger
        self.trade_logger = trade_logger
        self.fetch_candles = get_candles
        self.control = control
        self.alerter = alerter
        ec = config.engine(self.engine_id)
        self.params = ec.params
        self.rules = ec.rules
        self._factory = predictor_factory or (lambda: MLPredictor(
            self.params.get("model_dir", str(DEFAULT_MODEL_DIR)), config.symbol, config.timeframe))
        self.predictor: Optional[MLPredictor] = None
        self.load_error: Optional[str] = None
        self._last_load_alert = 0.0
        self.cooldown_filter = CooldownFilter(
            cooldown_hours=self.rules.cooldown_hours,
            state_path=str(Path(config.logging.output_path) / "ml_cooldown_state.json"),
            update_on_ignored=self.rules.cooldown_chain)
        self._last_processed_open_time = None

    def _no(self, reason: str, direction: Optional[Direction] = None,
            p0: Optional[float] = None) -> TradeDecision:
        return TradeDecision(take_trade=False, direction=direction, p0=p0,
                             reason=f"[ml] {reason}", source="ml")

    def _ensure_model(self) -> bool:
        if self.predictor is None:
            try:
                self.predictor = self._factory()
                self.load_error = None
                self.alerter.send("ML model loaded and ready.", level="INFO")
            except Exception as e:
                self.load_error = str(e)
                if time.time() - self._last_load_alert > 3600:
                    self._last_load_alert = time.time()
                    self.alerter.send(f"ML engine is ON but its model cannot be loaded: {e}. "
                                      f"No ML signals until a valid bundle is in place.")
                return False
        else:
            self.predictor.maybe_reload()
        return True

    def model_info(self) -> Optional[dict]:
        if self.predictor is None or self.predictor.meta is None:
            return {"loaded": False, "error": self.load_error}
        m = self.predictor.meta
        return {"loaded": True, "valid_for_month": m.get("valid_for_month"),
                "created_at": m.get("created_at"), "age_days": round(self.predictor.age_days(), 1),
                "features": len(m.get("features", []))}

    def check_for_signal(self) -> TradeDecision:
        if not self._ensure_model():
            return self._no(f"model not loaded: {self.load_error}")
        meta_month = str(self.predictor.meta.get("valid_for_month", ""))
        this_month = datetime.now(timezone.utc).strftime("%Y-%m")
        if meta_month and meta_month != this_month:
            logger.warning("ML model is for %s but it is %s - make sure this is the model you want",
                           meta_month, this_month)

        long_thr, short_thr, errs = effective_thresholds(self.params, self.control.overrides("ml"))
        for e in errs:
            logger.error("[ml] %s", e)

        try:
            raw = self.fetch_candles()
        except Exception as e:
            self.trade_logger.error(f"ML: candle read failed: {e}")
            return self._no(f"candle read failed: {e}")
        if len(raw) < 400:
            return self._no(f"only {len(raw)} candles available, need >= 400")

        last_open = raw.index[-1]
        if self._last_processed_open_time == last_open:
            return self._no("already processed this candle")
        self._last_processed_open_time = last_open

        try:
            feats = build_all_features(raw)
            prediction = self.predictor.predict(feats.iloc[[-1]], long_thr, short_thr)
        except ModelError as e:
            self.trade_logger.error(f"ML: {e}")
            return self._no(str(e))
        except Exception as e:
            logger.exception("ML feature/predict failure")
            self.trade_logger.error(f"ML: feature/predict failure: {e}")
            return self._no(f"feature/predict failure: {e}")

        p0 = float(raw["close"].iloc[-1])
        signal_time = (last_open + pd.Timedelta(hours=1)).to_pydatetime()
        logger.info("ML prediction: P(up)=%.4f (long>=%.3f, short<=%.3f) -> %s (model %s)",
                    prediction.p_up, long_thr, short_thr, prediction.direction, prediction.model_month)
        if prediction.direction is None:
            return self._no(f"no signal: P(up)={prediction.p_up:.3f} is between "
                            f"{short_thr:.2f} and {long_thr:.2f}", p0=p0)

        direction = Direction.LONG if prediction.direction == "LONG" else Direction.SHORT
        self.trade_logger.signal_detected(
            direction=direction.value, signal_time_utc=signal_time.isoformat(), p0=p0,
            notes=f"source=ml p_up={prediction.p_up:.4f} long>={long_thr} short<={short_thr} "
                  f"model={prediction.model_month}")

        cooldown = self.cooldown_filter.check_and_update(signal_time)
        conflict_open = None
        if cooldown.passed and not self.rules.allow_stacking:
            conflict_open = has_open_position_same_direction(self.ledger, self.engine_id, direction)

        if not cooldown.passed:
            decision = self._no(f"cooldown filter: gap={cooldown.gap_hours:.3f}h <= "
                                f"{self.rules.cooldown_hours}h since last ML signal", direction, p0)
        elif conflict_open:
            decision = self._no(f"position conflict: {direction.value} position already open",
                                direction, p0)
        else:
            decision = TradeDecision(
                take_trade=True, direction=direction, p0=p0, source="ml",
                reason=f"[ml] P(up)={prediction.p_up:.3f} -> {direction.value}")

        self.trade_logger.filter_result(
            direction=direction.value, cooldown_ok=cooldown.passed,
            conflict_ok=(conflict_open is not True) if cooldown.passed else False,
            decision="TakeTrade" if decision.take_trade else "DontTakeTrade",
            reason=decision.reason, p0=p0)
        return decision
