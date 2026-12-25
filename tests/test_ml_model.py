import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("catboost")
ta = pytest.importorskip("pandas_ta")
if not hasattr(ta, "rsi"):
    pytest.skip("real pandas_ta not installed", allow_module_level=True)

import training_reference as T                      # noqa: E402
from ml_engine import features as B                  # noqa: E402
from ml_engine import train as TR                    # noqa: E402


def synth(n=4000, seed=1, start="2025-01-01", extra=False):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="1h")
    close = 60000 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.0005, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.002, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.002, n)))
    vol = rng.lognormal(7, 0.4, n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)
    if extra:
        df["quote_volume"] = vol * close
        df["trades"] = rng.integers(1000, 5000, n).astype(float)
        df["taker_buy_base"] = vol * rng.uniform(0.3, 0.7, n)
        df["taker_buy_quote"] = df["taker_buy_base"] * close
    return df


def _same(a, b):
    return np.allclose(a.astype(float).values, b.astype(float).values, rtol=1e-6, atol=1e-9, equal_nan=True)


def test_bot_features_equal_the_training_script_for_all_115():
    raw = synth()
    ref = T.full_pipeline(raw.copy(), raw.copy())
    bot = B.build_all_features(raw.copy())
    warm = 400
    missing = [f for f in T.FEATURES if f not in bot.columns]
    assert missing == []
    bad = [f for f in T.FEATURES if not _same(ref[f].iloc[warm:], bot[f].iloc[warm:])]
    assert bad == []


def test_extra_live_columns_do_not_change_the_model_features():
    plain, rich = synth(), synth(extra=True)
    a, b = B.build_all_features(plain), B.build_all_features(rich)
    assert [f for f in T.FEATURES if not _same(a[f].iloc[400:], b[f].iloc[400:])] == []


def test_model_features_is_exactly_the_notebooks_feature_list():
    assert B.MODEL_FEATURES == T.FEATURES and len(B.MODEL_FEATURES) == 115
    assert set(B.REFERENCE_FEATURES) <= set(B.MODEL_FEATURES)
    assert B.FEATURE_SETS["model_features"] is B.MODEL_FEATURES


def test_live_rolling_window_matches_full_history_on_the_newest_rows():
    full = synth(n=9000, seed=3)
    win = full.iloc[-4000:]
    a = B.build_all_features(full).iloc[-30:]
    b = B.build_all_features(win).iloc[-30:]
    worst = max(float(np.nanmax(np.abs(a[f].values - b[f].values) /
                                (np.abs(a[f].values) + 1e-9))) for f in T.FEATURES)
    assert worst < 1e-3, f"largest relative difference {worst}"


def test_self_reference_constants_match_how_the_model_was_trained():
    f = B.build_all_features(synth()).iloc[500:]
    assert (f["eth_btc_ratio"] == 1.0).all() and (f["eth_btc_momentum"] == 0.0).all()
    assert (f["btc_eth_agreement"] == 1).all()
    assert np.allclose(f["btc_lead_1"].values, f["return_lag_1"].values, equal_nan=True)


def test_a_real_reference_asset_changes_only_the_reference_columns():
    raw, other = synth(seed=1), synth(seed=9)
    own = B.build_all_features(raw)
    cross = B.build_all_features(raw, ref=other)
    assert not _same(own["btc_return_1"].iloc[300:], cross["btc_return_1"].iloc[300:])
    plain = [f for f in T.FEATURES if f not in B.REFERENCE_FEATURES]
    assert all(_same(own[f].iloc[400:], cross[f].iloc[400:]) for f in plain)


@pytest.mark.parametrize("barrier,look", [(0.02, 240), (0.01, 40)])
def test_vectorised_label_equals_the_notebooks_loop(barrier, look):
    raw = synth(n=1500, seed=5)
    ref = T.build_target(raw.copy(), threshold=barrier, max_lookahead=look)
    label, ahead = TR.make_label(raw, barrier, look, chunk=400)
    got = pd.Series(label, index=raw.index).dropna()
    assert got.index.equals(ref.index)
    assert (got.astype(int).values == ref["result"].values).all()
    assert (pd.Series(ahead, index=raw.index).dropna().astype(int).values == ref["candles_ahead"].values).all()


@pytest.mark.parametrize("y,m,d", [(2026, 11, 12), (2026, 3, 6), (2026, 1, 12), (2025, 2, 12), (2026, 12, 3)])
def test_split_equals_the_notebooks_split_when_purge_is_zero(y, m, d):
    idx = pd.date_range("2023-01-01", "2026-12-31 23:00", freq="1h")
    df = pd.DataFrame({"x": 1.0}, index=idx)
    tr0, va0, te0 = T.split_data(df, y, m, d)
    tr, va, te = TR.split_by_month(df, f"{y}-{m:02d}", d, purge_hours=0)
    assert tr.index.equals(tr0.index) and va.index.equals(va0.index) and te.index.equals(te0.index)


def test_purge_keeps_look_ahead_labels_from_crossing_the_boundaries():
    idx = pd.date_range("2024-01-01", "2026-12-31 23:00", freq="1h")
    df = pd.DataFrame({"x": 1.0}, index=idx)
    tr, va, te = TR.split_by_month(df, "2026-06", 6, purge_hours=240)
    assert tr.index[-1] <= pd.Timestamp("2025-12-01") - pd.Timedelta(hours=241)
    assert va.index[-1] <= pd.Timestamp("2026-06-01") - pd.Timedelta(hours=241)
    assert te.index[0] == pd.Timestamp("2026-06-01")


def test_deploy_mode_validates_on_the_last_months_and_trains_on_the_rest():
    idx = pd.date_range("2025-01-01", "2026-10-15", freq="1h")
    df = pd.DataFrame({"x": 1.0}, index=idx)
    tr, va, te = TR.split_by_month(df, None, 3, purge_hours=0)
    assert te is None
    assert va.index[0] == pd.Timestamp("2026-08-01") and va.index[-1] == idx[-1]
    assert tr.index[-1] < pd.Timestamp("2026-08-01")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("train")
    raw = synth(n=7000, seed=11, start="2025-01-01")
    csv = tmp / "btc.csv"
    raw.rename_axis("timestamp").reset_index().to_csv(csv, index=False)
    out = tmp / "bundle"
    args = TR.parse(["--csv", str(csv), "--symbol", "BTCUSDT", "--out", str(out),
                     "--val-months", "2", "--iterations", "40", "--valid-for", "2026-11"])
    assert TR.run(args) == 0
    return out, raw


def test_train_writes_a_bundle_the_bot_accepts(trained):
    out, _ = trained
    meta = json.loads((out / "meta.json").read_text())
    assert meta["symbol"] == "BTCUSDT" and meta["interval"] == "1h"
    assert meta["features"] == B.MODEL_FEATURES
    assert meta["label"]["barrier_pct"] == 0.02 and meta["label"]["max_lookahead"] == 240
    assert meta["valid_for_month"] == "2026-11"
    assert (out / "model.cbm").exists()


def test_bundle_for_another_symbol_is_refused(trained):
    from ml_engine.predictor import MLPredictor, ModelError
    out, _ = trained
    with pytest.raises(ModelError):
        MLPredictor(str(out), "ETHUSDT", "1h")


def test_make_meta_builds_a_valid_bundle_from_a_bare_model_file(trained, tmp_path):
    from catboost import CatBoostClassifier
    from ml_engine import make_meta
    out, _ = trained
    bare = tmp_path / "model.cbm"
    CatBoostClassifier().load_model(str(out / "model.cbm")).save_model(str(bare))
    dest = tmp_path / "made"
    assert make_meta.main(["--model", str(bare), "--symbol", "BTCUSDT", "--valid-for", "2026-12",
                           "--out", str(dest)]) == 0
    meta = json.loads((dest / "meta.json").read_text())
    assert meta["features"] == B.MODEL_FEATURES and meta["valid_for_month"] == "2026-12"
    from ml_engine.predictor import MLPredictor
    MLPredictor(str(dest), "BTCUSDT", "1h")


def test_make_meta_refuses_a_model_with_features_the_bot_cannot_compute(tmp_path, capsys):
    from catboost import CatBoostClassifier
    from ml_engine import make_meta
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"return_1": rng.normal(size=300), "funding_rate_zscore": rng.normal(size=300)})
    y = (X["return_1"] > 0).astype(int)
    m = CatBoostClassifier(iterations=5, verbose=0).fit(X, y)
    m.save_model(str(tmp_path / "m.cbm"))
    assert make_meta.main(["--model", str(tmp_path / "m.cbm"), "--symbol", "BTCUSDT",
                           "--valid-for", "2026-12", "--out", str(tmp_path / "o")]) == 1
    assert "funding_rate_zscore" in capsys.readouterr().out
    assert not (tmp_path / "o").exists()
