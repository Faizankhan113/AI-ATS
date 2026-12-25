from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import shutil
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from core.config_loader import ConfigError
from core.control import Control
from core.demo_config import load_demo_config
from core.logger import TradeLogger
from core.market import ScopedControl
from engines.runner import EngineRunner
from ledger.db import Ledger
from signal_engine.signal_service import SignalService


EXAMPLE = Path(__file__).resolve().parents[1] / 'config/config.example.yaml'


def test_example_contract(tmp_path):
    cfg = load_demo_config(EXAMPLE, tmp_path)
    eth, btc = cfg.markets['ETHUSDT'], cfg.markets['BTCUSDT']
    assert cfg.primary_symbol == 'ETHUSDT'
    assert cfg.engine_defaults() == {'supertrend@ETHUSDT': True, 'ml@BTCUSDT': True}
    assert eth.engine('supertrend').rules.dca_levels_pct == (3.0,)
    assert btc.engine('ml').params['model_dir'] == str(tmp_path / 'models/demo_btc')
    assert btc.candles.history_candles == 6000
    assert eth.ledger_path != btc.ledger_path
    assert eth.logging.output_path != btc.logging.output_path
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('change', [
    lambda d: d.update(mode='mainnet'),
    lambda d: d.update(timeframe='4h'),
    lambda d: d.update(control_path='/etc/control.json'),
    lambda d: d.update(control_path='../control.json'),
    lambda d: d['markets']['BTCUSDT']['candles'].update(data_source='binance'),
    lambda d: d['markets']['BTCUSDT']['engines']['ml']['params'].update(short_threshold=0.9),
    lambda d: d['markets']['ETHUSDT']['engines']['supertrend']['rules'].update(tp_schedule_pct=[4.0]),
    lambda d: d['markets']['ETHUSDT']['engines']['supertrend']['rules'].update(allow_stacking='false'),
    lambda d: d['markets']['ETHUSDT']['engines']['supertrend']['rules'].update(sl_pct=float('inf')),
    lambda d: d['markets']['BTCUSDT'].update(ledger_path=d['markets']['ETHUSDT']['ledger_path']),
    lambda d: d.update(api_key='not-allowed'),
])
def test_invalid_config(tmp_path, change):
    raw = yaml.safe_load(EXAMPLE.read_text())
    change(raw)
    p = tmp_path / 'invalid.yaml'
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError):
        load_demo_config(p, tmp_path / 'runtime')
    assert not (tmp_path / 'runtime').exists()


def test_symlink_escape(tmp_path):
    workspace = tmp_path / 'runtime'
    workspace.mkdir()
    (workspace / 'candles').symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ConfigError):
        load_demo_config(EXAMPLE, workspace)


def test_yaml_to_eth_runner_and_ledger(tmp_path):
    cfg = load_demo_config(EXAMPLE, tmp_path)
    eth = cfg.markets['ETHUSDT']
    csv = Path(eth.csv_path)
    csv.parent.mkdir(parents=True)
    pd.DataFrame([
        ['2024-01-01T00:00:00Z', 102, 103, 98, 99, 1, 100, -1],
        ['2024-01-01T01:00:00Z', 99, 103, 98, 102, 1, 90, 1],
        ['2024-01-01T02:00:00Z', 102, 103, 101, 102, 1, 90, 1],
    ], columns=list(vars(eth.csv_columns).values())).to_csv(csv, index=False)
    Path(eth.ledger_path).parent.mkdir(parents=True)
    ledger = Ledger(eth.ledger_path)
    control = Control(cfg.control_path, cfg.engine_defaults())
    scoped = ScopedControl(control, eth.symbol, cfg.primary_symbol)
    log = TradeLogger(eth.logging.output_path, fmt='jsonl')
    try:
        signal = SignalService(eth, ledger, log, now_fn=lambda: datetime(2024, 1, 1, 2, 30, tzinfo=timezone.utc))
        runner = EngineRunner(eth, {'supertrend': signal}, scoped, ledger, log)
        decision = runner.check_for_signals()[0]
        assert decision.take_trade and decision.direction.value == 'LONG'
        assert decision.symbol == 'ETHUSDT'
        control.set_engine('supertrend@ETHUSDT', False)
        assert runner.check_for_signals() == []
        with sqlite3.connect(eth.ledger_path) as db:
            assert db.execute('SELECT COUNT(*) FROM engine_signals').fetchone()[0] == 1
    finally:
        ledger.close()


def test_relocated_source_defaults(tmp_path):
    source = EXAMPLE.parents[1]
    checkout = tmp_path / 'renamed checkout'
    checkout.mkdir()
    for directory in ('core', 'config', 'data_fetching', 'signal_engine', 'deploy', 'ledger'):
        shutil.copytree(source / directory, checkout / directory,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    outside = tmp_path / 'unrelated cwd'
    outside.mkdir()
    script = """
import sys
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
sys.path.insert(0, sys.argv[1])
from core.demo_config import load_demo_config
from ledger.db import Ledger
from signal_engine.cooldown_filter import CooldownFilter
root = Path(sys.argv[1]) / 'example-data'
cfg = load_demo_config()
assert cfg.control_path == str(root / 'control.json')
eth = cfg.markets['ETHUSDT']
btc = cfg.markets['BTCUSDT']
assert eth.csv_path == str(root / 'candles/eth_working.csv')
assert btc.engine('ml').params['model_dir'] == str(root / 'models/demo_btc')
raw = Path(eth.candles.path)
raw.parent.mkdir(parents=True)
prices = list(range(100, 500))
pd.DataFrame(dict(timestamp=pd.date_range('2024-01-01', periods=len(prices), freq='h'),
    open=prices, high=[x+1 for x in prices], low=[x-1 for x in prices],
    close=prices, volume=1)).to_csv(raw, index=False)
for market in cfg.markets.values():
    ledger = Ledger(market.ledger_path)
    ledger.close()
state = CooldownFilter(2)
assert state.state_path == root / 'logs/eth/cooldown_state.json'
assert state.check_and_update(datetime(2024, 1, 1, tzinfo=timezone.utc)).passed
assert state.state_path.is_file()
"""
    subprocess.run([sys.executable, '-I', '-c', script, str(checkout)], cwd=outside, check=True)
    supertrend = checkout / 'data_fetching/supertrend.py'
    subprocess.run([sys.executable, str(supertrend), 'backfill'], cwd=outside, check=True)
    subprocess.run([sys.executable, str(supertrend)], cwd=outside, check=True)
    subprocess.run([sys.executable, str(checkout / 'deploy/scripts/backup_ledger.py'), '--no-prune'],
                   cwd=outside, check=True)
    workspace = checkout / 'example-data'
    assert (workspace / 'candles/eth_working.csv').is_file()
    assert len(list((workspace / 'backups').glob('*.sqlite'))) == 2
    assert not list(outside.iterdir())
