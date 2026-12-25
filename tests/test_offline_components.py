from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import sqlite3
import numpy as np
import pandas as pd
import pytest

from core.config_loader import CsvColumnsConfig, EngineRules
from core.control import Control, EntryGate
from core.market import ScopedControl
from core.candle_store import klines_to_frame
from core.logger import TradeLogger
from data_fetching.supertrend import compute_supertrend, backfill_historical_supertrend, update_supertrend_incremental
from ledger.db import Ledger
from signal_engine.csv_reader import Candle
from signal_engine.flip_detector import Direction, detect_flip
from signal_engine.cooldown_filter import CooldownFilter
from signal_engine.signal_service import SignalService
from engines.runner import EngineRunner
from engines.monthly_guard import MonthlyGuard
from position_monitor.tp_sl_calculator import compute_tp_sl
from position_monitor.dca_manager import dca_level_prices
from execution.order_identifiers import client_order_id, engine_of_client_id
from ml_engine.bundle import save_model_bundle
from ml_engine.predictor import MLPredictor, ModelError


def rules(**changes):
    defaults = dict(initial_size_usdt=11, dca_addition_usdt=7, dca_levels_pct=(3.0,),
        tp_schedule_pct=(4.0, 1.5), sl_pct=8.0, entry_order_type="LIMIT", entry_offset_pct=0.0,
        tp_order_type="limit", tp_sl_basis="fill", allow_stacking=False, cooldown_hours=2.0,
        cooldown_chain=True, directions=("LONG", "SHORT"))
    return EngineRules(**(defaults | changes))


def candle(open_, close, band, direction, hour=0, high=None, low=None):
    return Candle(datetime(2024, 1, 1, hour, tzinfo=timezone.utc), open_,
        high if high is not None else max(open_, close), low if low is not None else min(open_, close),
        close, 1.0, band, direction)


def test_previous_band_cross_not_new_band():
    prev = candle(102, 99, 100, -1)
    curr = candle(99, 102, 90, 1, 1)
    assert detect_flip(prev, curr).direction == Direction.LONG
    assert detect_flip(prev, curr).p0 == 102


def test_wick_only_rejected():
    assert detect_flip(candle(102, 99, 100, -1), candle(101, 102, 90, 1, 1, low=98)) is None


def test_short_cross():
    assert detect_flip(candle(99, 102, 100, 1), candle(102, 99, 110, -1, 1)).direction == Direction.SHORT


def test_no_transition():
    assert detect_flip(candle(99, 102, 90, 1), candle(101, 104, 92, 1, 1)) is None


def test_cooldown_persistence(tmp_path):
    t = datetime(2024, 1, 1, tzinfo=timezone.utc)
    p = str(tmp_path / "cooldown.json")
    assert CooldownFilter(2, p).check_and_update(t).passed
    assert not CooldownFilter(2, p).check_and_update(t + timedelta(hours=2)).passed
    assert CooldownFilter(2, p).check_and_update(t + timedelta(hours=5)).passed


def test_closed_candles_only():
    row = [0, "1", "2", "1", "2", "3", 3599999, "5", 6, "1", "2", "0"]
    next_row = [3600000, *row[1:6], 7199999, *row[7:]]
    df = klines_to_frame([next_row, row, row], now_ms=3600000)
    assert len(df) == 1 and df.iloc[0].close == 2


def raw(n=450):
    x = np.arange(n); close = 100 + 10*np.sin(x/8)
    return pd.DataFrame(dict(timestamp=pd.date_range('2024-01-01', periods=n, freq='h'),
        open=close, high=close+1, low=close-1, close=close, volume=np.ones(n)))


def test_supertrend_pure_and_incremental(tmp_path):
    data = raw(); initial = data.iloc[:420]
    a, b = tmp_path/'raw.csv', tmp_path/'working.csv'
    initial.to_csv(a,index=False)
    result=compute_supertrend(initial)
    assert 'supertrend_value' not in initial and set(result.trend_direction.iloc[20:]) <= {-1,1}
    backfill_historical_supertrend('demo', str(a), str(b), keep_rows=30)
    data.to_csv(a,index=False)
    update_supertrend_incremental('demo', str(a), str(b), context_rows=300, keep_rows=30)
    working=pd.read_csv(b)
    expected=compute_supertrend(data).tail(30)
    assert len(working)==30 and np.array_equal(working.trend_direction,expected.trend_direction)
    assert np.allclose(working.supertrend_value,expected.supertrend_value)


def test_ledger_dedup_and_weighted_fill(tmp_path):
    ledger=Ledger(str(tmp_path/'ledger.sqlite'))
    try:
        ledger.create_position('p','supertrend','LONG',100,rules())
        assert ledger.record_fill('p','supertrend','LONG','ENTRY',1,100,order_id='one')
        assert not ledger.record_fill('p','supertrend','LONG','ENTRY',1,100,order_id='one')
        assert ledger.record_fill('p','supertrend','LONG','DCA',2,91,order_id='two')
        assert ledger.position_qty('p')==3 and ledger.position_avg_entry('p')==94
        assert ledger.get_position('p').rules == rules()
    finally: ledger.close()


def test_frozen_rules_price_calculation():
    r=rules()
    assert dca_level_prices(Direction.LONG,100,r)==[97.0]
    assert compute_tp_sl(Direction.LONG,100,1,r).tp_price==pytest.approx(101.5)
    assert compute_tp_sl(Direction.SHORT,100,1,r).sl_price==pytest.approx(108)


def test_gate_scoping_and_monthly_guard(tmp_path):
    c=Control(str(tmp_path/'control.json'), {'ml@BTCUSDT': True, 'supertrend@ETHUSDT': True})
    btc=ScopedControl(c,'BTCUSDT','ETHUSDT'); eth=ScopedControl(c,'ETHUSDT','ETHUSDT')
    l=Ledger(':memory:'); alerts=[]
    try:
        t=[datetime(2024,1,1,tzinfo=timezone.utc)]
        cfg=SimpleNamespace(symbol='BTCUSDT',engines={'ml': SimpleNamespace(params={})})
        guard=MonthlyGuard(cfg,btc,l,SimpleNamespace(send=lambda text,level='ALERT': alerts.append(text)),now_fn=lambda:t[0])
        c.refresh(); guard.check(); assert btc.engine_enabled('ml')
        t[0]=datetime(2024,2,1,tzinfo=timezone.utc); guard.check()
        assert not btc.engine_enabled('ml') and eth.engine_enabled('supertrend') and alerts
        g=EntryGate(c); g.set_hold('synthetic mismatch'); assert not g.allow()[0]
        g.clear_hold(); assert g.allow()[0]
    finally:l.close()


def test_signal_service_closed_bar_and_runner(tmp_path):
    cols=CsvColumnsConfig('timestamp','open','high','low','close','volume','supertrend_value','trend_direction')
    csv=tmp_path/'working.csv'
    pd.DataFrame([['2024-01-01T00:00:00Z',102,103,98,99,1,100,-1],
                  ['2024-01-01T01:00:00Z',99,103,98,102,1,90,1],
                  ['2024-01-01T02:00:00Z',102,103,101,102,1,90,1]],columns=['timestamp','open','high','low','close','volume','supertrend_value','trend_direction']).to_csv(csv,index=False)
    ec=SimpleNamespace(rules=rules(),params={})
    cfg=SimpleNamespace(symbol='ETHUSDT', timeframe='1h',csv_path=str(csv),csv_columns=cols,csv_lookback_rows=3,
        logging=SimpleNamespace(output_path=str(tmp_path)), engine=lambda k:ec)
    l=Ledger(':memory:'); log=TradeLogger(str(tmp_path),fmt='jsonl'); c=Control(str(tmp_path/'control.json'))
    try:
        svc=SignalService(cfg,l,log,now_fn=lambda:datetime(2024,1,1,2,30,tzinfo=timezone.utc))
        runner=EngineRunner(cfg,{'supertrend':svc},c,l,log)
        d=runner.check_for_signals()[0]
        assert d.take_trade and d.direction==Direction.LONG and d.symbol=='ETHUSDT'
        assert not runner.check_for_signals()[0].take_trade
    finally:l.close()


def test_order_identity():
    assert engine_of_client_id(client_order_id('ml','E','12345678-test'))=='ml'


def test_two_ledger_backup(tmp_path):
    path=Path(__file__).resolve().parents[1]/'deploy/scripts/backup_ledger.py'
    spec=importlib.util.spec_from_file_location('backup_ledger',path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    logs=tmp_path/'logs'; logs.mkdir(); dst=tmp_path/'backups'
    a=Ledger(str(logs/'ledger.sqlite')); b=Ledger(str(logs/'ledger_BTCUSDT.sqlite'))
    try:
        mod.backup_all(logs,dst,prune=False)
        files=list(dst.glob('*.sqlite')); assert len(files)==2
        for f in files:
            with sqlite3.connect(f.as_uri()+'?mode=ro',uri=True) as db:
                assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    finally:a.close(); b.close()


def test_catboost_bundle_inference(tmp_path):
    CatBoostClassifier = pytest.importorskip("catboost").CatBoostClassifier
    x=pd.DataFrame({'synthetic_feature':np.arange(100,dtype=float)})
    model=CatBoostClassifier(iterations=8,thread_count=1,verbose=False,allow_writing_files=False).fit(x,(x.iloc[:,0]>50).astype(int))
    out=save_model_bundle(model,list(x.columns),str(tmp_path/'bundle'),'BTCUSDT','1h','2024-01')
    pred=MLPredictor(str(out),'BTCUSDT','1h')
    assert pred.predict(x.iloc[[-1]],.6,.4).p_up==pytest.approx(model.predict_proba(x.iloc[[-1]])[0,1])
    with pytest.raises(ModelError): MLPredictor(str(out),'ETHUSDT','1h')
    with pytest.raises(ModelError): pred.predict(pd.DataFrame({'wrong':[1]}),.6,.4)


def test_funding_allocation_conserves_booked_amount():
    from decimal import Decimal
    from funding.allocation import split_funding
    status, shares, _ = split_funding(Decimal('0.33'), [('a','LONG',Decimal(1)),('b','LONG',Decimal(2))])
    assert status=='ALLOCATED'
    assert sum(Decimal(s['share']) for s in shares)==Decimal('0.33')


def test_backup_missing_second_ledger_fails_without_publication(tmp_path):
    path=Path(__file__).resolve().parents[1]/'deploy/scripts/backup_ledger.py'
    spec=importlib.util.spec_from_file_location('backup_ledger',path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    logs=tmp_path/'logs'; logs.mkdir(); dst=tmp_path/'backups'
    a=Ledger(str(logs/'ledger.sqlite'))
    try:
        with pytest.raises(FileNotFoundError): mod.backup_all(logs,dst)
        assert not list(dst.glob('*.sqlite'))
        assert not (logs/'ledger_BTCUSDT.sqlite').exists()
    finally:a.close()
