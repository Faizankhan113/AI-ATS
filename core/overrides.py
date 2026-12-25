from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

from core.config_loader import ConfigError, EngineRules, validate_ml_thresholds

RULE_KEYS = ("tp_pct", "sl_pct")
ML_KEYS = ("long_threshold", "short_threshold")
ALL_KEYS = RULE_KEYS + ML_KEYS


def effective_rules(rules: EngineRules, overrides: Dict[str, float]) -> Tuple[EngineRules, List[str]]:
    errors: List[str] = []
    out = rules
    if "sl_pct" in overrides:
        v = _num(overrides["sl_pct"])
        if v is not None and v > 0:
            out = dataclasses.replace(out, sl_pct=v)
        else:
            errors.append(f"sl_pct override {overrides['sl_pct']!r} ignored (must be a number > 0)")
    if "tp_pct" in overrides:
        v = _num(overrides["tp_pct"])
        if rules.dca_levels_pct:
            errors.append("tp_pct override ignored: this engine uses DCA (TP depends on the number of additions)")
        elif v is not None and v > 0:
            out = dataclasses.replace(out, tp_schedule_pct=(v,))
        else:
            errors.append(f"tp_pct override {overrides['tp_pct']!r} ignored (must be a number > 0)")
    return out, errors


def effective_thresholds(params: dict, overrides: Dict[str, float]) -> Tuple[float, float, List[str]]:
    long_thr = _num(params.get("long_threshold"))
    short_thr = _num(params.get("short_threshold"))
    errors: List[str] = []
    cand_long = _num(overrides.get("long_threshold", long_thr))
    cand_short = _num(overrides.get("short_threshold", short_thr))
    try:
        validate_ml_thresholds(cand_long, cand_short)
        if cand_long is None or cand_short is None:
            raise ConfigError("threshold missing")
        return cand_long, cand_short, errors
    except ConfigError as e:
        errors.append(f"threshold override ignored: {e}")
        return long_thr, short_thr, errors


def _num(v) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
