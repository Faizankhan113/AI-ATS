"""
ml_engine/train.py - build a model bundle for ONE token from its candle CSV.

This is the operator's training pipeline (CatBoost, UP vs DOWN, 1h) moved into the project so that
training and live trading use the SAME feature code (ml_engine/features.py) and the bundle comes
out ready to drop into the bot (model.cbm + meta.json):

  # deploy a model for next month: validate on the last 12 months, train on everything before
  python -m ml_engine.train --csv example-data/candles/btc_raw.csv --symbol BTCUSDT --out example-data/models/demo_btc

  # backtest-style run, like the notebook: test on one month, validate on the 12 before it
  python -m ml_engine.train --csv example-data/candles/btc_raw.csv --symbol BTCUSDT --test-month 2025-11 --no-save

  # same, for the last 6 months in turn (training runs once per month; slow)
  python -m ml_engine.train --csv example-data/candles/btc_raw.csv --symbol BTCUSDT --test-month 2025-11 --walk-forward 6 --no-save

CSV: one row per candle, a `timestamp` (or `open_time`) column = candle OPEN time in UTC, and
open, high, low, close, volume (extra columns such as quote_volume, trades, taker_buy_base are
used if present). It must be the same market data the bot will trade (Binance USDS-M futures).

Differences from the notebook, on purpose (all switchable):
  * --purge-hours (default = the label look-ahead): labels look up to 240 candles into the future,
    so rows within 240 clock hours before validation/test are excluded. The
    bound assumes contiguous hourly data; gaps weaken it. --purge-hours 0 disables purge.
  * the label is the notebook's rule (first touch of +/-barrier within the look-ahead, a candle that
    touches both is skipped, unresolved rows dropped), computed vectorised; a test proves it
    equals the notebook's loop.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from ml_engine.features import FEATURE_SETS, build_all_features

DEFAULT_PARAMS = dict(
    iterations=10000, depth=8, learning_rate=0.01, l2_leaf_reg=5, min_data_in_leaf=10,
    subsample=0.9, colsample_bylevel=0.9, early_stopping_rounds=300, eval_metric="AUC",
    random_seed=42, verbose=200,
)
EXTRA_COLUMNS = ["quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]


def load_candles(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    tcol = "timestamp" if "timestamp" in df.columns else ("open_time" if "open_time" in df.columns else None)
    if tcol is None:
        raise ValueError("CSV needs a 'timestamp' (or 'open_time') column with the candle OPEN time (UTC)")
    df[tcol] = pd.to_datetime(df[tcol])
    df = df.set_index(tcol).sort_index()
    df.index.name = None
    need = ["open", "high", "low", "close", "volume"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"CSV is missing columns: {miss}")
    cols = need + [c for c in EXTRA_COLUMNS if c in df.columns]
    df = df[cols].dropna(subset=need)
    if df.index.has_duplicates:
        raise ValueError("duplicate timestamps in CSV")
    gaps = df.index.to_series().diff().dropna()
    n_gap = int((gaps > pd.Timedelta(hours=1)).sum())
    if n_gap:
        print(f"WARNING: {n_gap} gap(s) in the candle series (missing hours); the largest is "
              f"{gaps.max()}. Features computed across a gap are distorted.")
    return df


def make_label(df: pd.DataFrame, barrier: float = 0.02, lookahead: int = 240,
               chunk: int = 20000) -> Tuple[np.ndarray, np.ndarray]:
    from numpy.lib.stride_tricks import sliding_window_view as swv
    closes, highs, lows = (df[c].to_numpy(float) for c in ("close", "high", "low"))
    n = len(df)
    pad = np.full(lookahead, np.nan)
    H = swv(np.r_[highs[1:], pad], lookahead)[:n]
    L = swv(np.r_[lows[1:], pad], lookahead)[:n]
    label = np.full(n, np.nan)
    ahead = np.full(n, np.nan)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        base = closes[s:e, None]
        up = H[s:e] >= base * (1 + barrier)
        down = L[s:e] <= base * (1 - barrier)
        clean = up ^ down
        first = clean.argmax(axis=1)
        has = clean.any(axis=1)
        rows = np.arange(e - s)
        is_up = up[rows, first]
        label[s:e] = np.where(has, np.where(is_up, 1.0, 0.0), np.nan)
        ahead[s:e] = np.where(has, first + 1, np.nan)
    return label, ahead


def build_dataset(raw: pd.DataFrame, feature_set: str, barrier: float, lookahead: int) -> pd.DataFrame:
    feats = FEATURE_SETS[feature_set]
    df = build_all_features(raw)
    label, ahead = make_label(df, barrier, lookahead)
    df = df.assign(result=label, candles_ahead=ahead)
    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise ValueError(f"feature set '{feature_set}' needs columns the data does not give: {missing[:6]}")
    df = df.dropna(subset=feats + ["result"]).copy()
    df["result"] = df["result"].astype(int)
    return df


def split_by_month(df: pd.DataFrame, test_month: Optional[str], val_months: int,
                   purge_hours: int) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    idx = df.index
    if test_month:
        t0 = pd.Period(test_month, "M").start_time
        t1 = (pd.Period(test_month, "M") + 1).start_time
        v0 = (pd.Period(test_month, "M") - val_months).start_time
        test = df[(idx >= t0) & (idx < t1)]
        v_end = t0
    else:
        last = idx[-1]
        v_end = (pd.Period(last, "M") + 1).start_time
        v0 = (pd.Period(last, "M") + 1 - val_months).start_time
        test = None
    purge = pd.Timedelta(hours=purge_hours)
    val = df[(idx >= v0) & (idx < v_end - purge)]
    train = df[idx < v0 - purge]
    return train, val, test


def train_model(X_train, y_train, X_val, y_val, params: Optional[dict] = None):
    from catboost import CatBoostClassifier
    model = CatBoostClassifier(**{**DEFAULT_PARAMS, **(params or {})})
    model.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)
    return model


def evaluate(model, X, y, long_thresholds=(0.55, 0.60, 0.65, 0.70)) -> dict:
    from sklearn.metrics import roc_auc_score
    p = model.predict_proba(X)[:, 1]
    yv = y.to_numpy()
    out = {"rows": int(len(yv)), "auc": float(roc_auc_score(yv, p)) if len(set(yv)) > 1 else None,
           "base_rate_up": float(yv.mean()), "by_threshold": []}
    days = max(len(yv) / 24, 1e-9)
    for t in long_thresholds:
        long_m, short_m = p >= t, p <= 1 - t
        n = int(long_m.sum() + short_m.sum())
        hit = int((yv[long_m] == 1).sum() + (yv[short_m] == 0).sum())
        out["by_threshold"].append({"threshold": t, "signals": n, "per_day": n / days,
                                    "accuracy": (hit / n) if n else None})
    return out


def print_eval(title: str, ev: dict) -> None:
    auc = "n/a" if ev["auc"] is None else f"{ev['auc']:.4f}"
    print(f"\n{title}: rows={ev['rows']:,}  AUC={auc}  share of UP labels={ev['base_rate_up']:.1%}")
    print(f"  {'P(up) >= t or <= 1-t':<24}{'signals':>9}{'per day':>9}{'accuracy':>10}")
    for r in ev["by_threshold"]:
        acc = "n/a" if r["accuracy"] is None else f"{r['accuracy']:.1%}"
        print(f"  t = {r['threshold']:<19.2f}{r['signals']:>9}{r['per_day']:>9.2f}{acc:>10}")


def run(args) -> int:
    feats = FEATURE_SETS[args.feature_set]
    raw = load_candles(args.csv)
    print(f"candles: {len(raw):,}  {raw.index[0]} -> {raw.index[-1]}")
    ds = build_dataset(raw, args.feature_set, args.barrier, args.lookahead)
    dist = ds["result"].value_counts(normalize=True)
    print(f"labelled rows: {len(ds):,} (barrier={args.barrier:.1%}, look-ahead={args.lookahead}h, "
          f"UP share {dist.get(1, 0):.1%}); features: {len(feats)} ('{args.feature_set}')")

    months = [args.test_month] if args.test_month else [None]
    if args.walk_forward:
        if not args.test_month:
            raise SystemExit("--walk-forward needs --test-month (the LAST month to test)")
        last = pd.Period(args.test_month, "M")
        months = [str(last - k) for k in range(args.walk_forward - 1, -1, -1)]

    model = None
    for tm in months:
        train, val, test = split_by_month(ds, tm, args.val_months, args.purge_hours)
        if len(train) < 1000 or len(val) < 100:
            raise SystemExit(f"not enough data for the split (train={len(train)}, val={len(val)}); "
                             f"reduce --val-months or add history")
        print(f"\n== {'test ' + tm if tm else 'deploy'}: train {len(train):,} "
              f"({train.index[0].date()} -> {train.index[-1].date()}) | val {len(val):,} "
              f"({val.index[0].date()} -> {val.index[-1].date()})"
              + (f" | test {len(test):,}" if test is not None else ""))
        model = train_model(train[feats], train["result"], val[feats], val["result"],
                            {"iterations": args.iterations} if args.iterations else None)
        print(f"best iteration: {model.best_iteration_}")
        print_eval("validation", evaluate(model, val[feats], val["result"]))
        if test is not None:
            if len(test) == 0:
                print("\n(test month has no labelled rows yet)")
            else:
                print_eval("TEST (never seen in training or early stopping)",
                           evaluate(model, test[feats], test["result"]))

    if args.no_save:
        print("\n--no-save: nothing written.")
        return 0
    if not args.out:
        raise SystemExit("give --out <folder> (or --no-save)")
    from ml_engine.bundle import save_model_bundle
    valid_for = args.valid_for or str(pd.Period(raw.index[-1], "M") + 1)
    out = save_model_bundle(
        model, feats, args.out, symbol=args.symbol, interval=args.interval, valid_for_month=valid_for,
        label={"barrier_pct": args.barrier, "max_lookahead": args.lookahead,
               "rule": "first candle touching +/-barrier; candles touching both are skipped"},
        notes=f"feature_set={args.feature_set}; data {raw.index[0]} -> {raw.index[-1]}; "
              f"val_months={args.val_months}; purge_hours={args.purge_hours}")
    print(f"\nbundle written to {out}")
    return self_check(out, args.symbol, args.interval, ds, feats)


def self_check(out: Path, symbol: str, interval: str, ds: pd.DataFrame, feats: List[str]) -> int:
    from ml_engine.predictor import MLPredictor
    p = MLPredictor(str(out), symbol, interval)
    row = ds[feats].iloc[[-1]]
    res = p.predict(row, 0.60, 0.40)
    direct = float(p._model.predict_proba(row[feats])[0][1])
    ok = abs(res.p_up - direct) < 1e-9
    print(f"self-check: bot-side predictor P(up)={res.p_up:.4f} == model {direct:.4f}: {'OK' if ok else 'MISMATCH'}")
    return 0 if ok else 1


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--symbol", required=True, help="e.g. BTCUSDT (goes into meta.json; the bot refuses a mismatch)")
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--out", help="folder for model.cbm + meta.json")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--feature-set", default="model_features", choices=sorted(FEATURE_SETS))
    ap.add_argument("--barrier", type=float, default=0.02, help="label barrier (notebook: 0.02)")
    ap.add_argument("--lookahead", type=int, default=240, help="label look-ahead in candles (notebook: 240)")
    ap.add_argument("--test-month", help="YYYY-MM; omit for deploy mode")
    ap.add_argument("--val-months", type=int, default=12)
    ap.add_argument("--purge-hours", type=int, default=None, help="default: = --lookahead")
    ap.add_argument("--walk-forward", type=int, default=0, help="test this many consecutive months")
    ap.add_argument("--valid-for", help="YYYY-MM written to meta.json (default: month after the data ends)")
    ap.add_argument("--iterations", type=int, default=0, help="override CatBoost iterations (quick tests)")
    a = ap.parse_args(argv)
    if a.purge_hours is None:
        a.purge_hours = a.lookahead
    return a


if __name__ == "__main__":
    sys.exit(run(parse()))
