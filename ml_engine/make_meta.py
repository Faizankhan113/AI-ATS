"""
ml_engine/make_meta.py - turn a model.cbm you already have into a bundle the bot accepts.

  python -m ml_engine.make_meta --model example-data/models/input/model.cbm --symbol BTCUSDT --valid-for 2025-12 --out example-data/models/demo_btc

Takes the feature names (and their order) from the model file itself, refuses the model if the
bot cannot produce on a synthetic full-column frame, reports which
named feature set it matches, and writes model.cbm + meta.json into --out.
This checks names, not real input finiteness or training provenance.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from ml_engine.bundle import save_model_bundle
from ml_engine.features import FEATURE_SETS, build_all_features


def live_columns() -> set:
    rng = np.random.default_rng(0)
    n = 1500
    idx = pd.date_range("2025-01-01", periods=n, freq="1h")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    raw = pd.DataFrame({"open": c, "high": c * 1.002, "low": c * 0.998, "close": c,
                        "volume": rng.lognormal(7, 0.4, n), "quote_volume": c * 1000.0,
                        "trades": rng.integers(1000, 5000, n).astype(float),
                        "taker_buy_base": rng.uniform(100, 900, n),
                        "taker_buy_quote": rng.uniform(1e4, 9e4, n)}, index=idx)
    return set(build_all_features(raw).columns)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--valid-for", required=True, help="YYYY-MM this model is meant for")
    ap.add_argument("--out", required=True)
    ap.add_argument("--barrier", type=float, default=0.02, help="label barrier it was trained with")
    ap.add_argument("--lookahead", type=int, default=240)
    ap.add_argument("--long-threshold", type=float, default=0.60)
    ap.add_argument("--short-threshold", type=float, default=0.40)
    a = ap.parse_args(argv)

    from catboost import CatBoostClassifier
    model = CatBoostClassifier()
    model.load_model(a.model)
    feats = list(model.feature_names_ or [])
    if not feats:
        print("ERROR: the model has no feature names (it was trained on a plain array). "
              "Retrain with a DataFrame, or use ml_engine.train.")
        return 1
    if list(model.classes_) != [0, 1]:
        print(f"ERROR: model classes must be [0, 1], got {list(model.classes_)}")
        return 1
    cols = live_columns()
    missing = [f for f in feats if f not in cols]
    if missing:
        print(f"ERROR: the bot cannot compute {len(missing)} of the model's {len(feats)} features: "
              f"{missing[:10]}")
        return 1
    matches = [name for name, fs in FEATURE_SETS.items() if list(fs) == feats]
    print(f"{len(feats)} features, all computable by the bot; "
          f"matches feature set: {matches[0] if matches else 'none (custom list)'}")
    out = save_model_bundle(
        model, feats, a.out, symbol=a.symbol, interval=a.interval, valid_for_month=a.valid_for,
        long_threshold=a.long_threshold, short_threshold=a.short_threshold,
        label={"barrier_pct": a.barrier, "max_lookahead": a.lookahead,
               "rule": "as given on the command line - check it is what the model was trained with"},
        notes=f"made from an existing model file ({a.model}) by ml_engine.make_meta")
    print(f"bundle written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
