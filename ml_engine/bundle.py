from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

MODEL_FILE = "model.cbm"
META_FILE = "meta.json"
SCHEMA_VERSION = 1


def save_model_bundle(model, features: list, out_dir: str, symbol: str,
                      interval: str, valid_for_month: str,
                      long_threshold: float = 0.60, short_threshold: float = 0.40,
                      label: Optional[dict] = None, notes: str = "") -> Path:
    import catboost
    import numpy
    import pandas
    try:
        import pandas_ta
        pta_version = getattr(pandas_ta, "version", "unknown")
    except Exception:  # pragma: no cover
        pta_version = "unknown"

    if not 0.0 < short_threshold < long_threshold < 1.0:
        raise ValueError("need 0 < short_threshold < long_threshold < 1")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / MODEL_FILE))
    meta = {
        "schema": SCHEMA_VERSION,
        "symbol": symbol,
        "interval": interval,
        "features": list(features),
        "long_threshold": float(long_threshold),
        "short_threshold": float(short_threshold),
        "valid_for_month": valid_for_month,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "label": label or {},
        "libs": {"catboost": catboost.__version__, "pandas": pandas.__version__,
                 "numpy": numpy.__version__, "pandas_ta": str(pta_version)},
        "notes": notes,
    }
    (out / META_FILE).write_text(json.dumps(meta, indent=2))
    return out


def read_meta(model_dir: str) -> dict:
    p = Path(model_dir) / META_FILE
    meta = json.loads(p.read_text())
    for key in ("symbol", "interval", "features", "created_at"):
        if key not in meta:
            raise ValueError(f"meta.json missing required key '{key}'")
    if meta.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"unsupported meta schema {meta.get('schema')}")
    return meta
