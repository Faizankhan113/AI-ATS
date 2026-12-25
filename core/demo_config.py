from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path

import yaml

from core.config_loader import (
    CandlesConfig, ConfigError, CsvColumnsConfig, EngineRules, TriggerConfig,
    instance_id, validate_ml_thresholds,
)


@dataclass(frozen=True)
class DemoEngineConfig:
    enabled: bool
    params: dict
    rules: EngineRules


@dataclass(frozen=True)
class DemoLoggingConfig:
    output_path: str


@dataclass(frozen=True)
class DemoMarketConfig:
    symbol: str
    timeframe: str
    csv_path: str
    csv_columns: CsvColumnsConfig
    csv_lookback_rows: int
    trigger: TriggerConfig
    ledger_path: str
    logging: DemoLoggingConfig
    candles: CandlesConfig
    engines: dict[str, DemoEngineConfig]

    def engine(self, engine_id: str) -> DemoEngineConfig:
        return self.engines[engine_id]


@dataclass(frozen=True)
class DemoConfig:
    primary_symbol: str
    control_path: str
    markets: dict[str, DemoMarketConfig]

    def engine_defaults(self) -> dict[str, bool]:
        return {instance_id(eid, symbol): engine.enabled
                for symbol, market in self.markets.items()
                for eid, engine in market.engines.items()}


def _mapping(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ConfigError(f"Invalid fields in {name}; expected {', '.join(sorted(keys))}")
    return value


def _number(value, name, minimum=0, strict=False):
    if (type(value) not in (int, float) or not isfinite(value)
            or value < minimum or (strict and value == minimum)):
        raise ConfigError(f"Invalid numeric value for {name}")
    return value


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ConfigError(f"Invalid integer for {name}")
    return value


def _bool(value, name):
    if type(value) is not bool:
        raise ConfigError(f"Expected boolean for {name}")
    return value


def _path(value, root):
    if not isinstance(value, str) or not value:
        raise ConfigError("Expected relative runtime path")
    p = Path(value)
    if p.is_absolute() or '..' in p.parts or p == Path('.'):
        raise ConfigError("Runtime paths must be relative to the offline workspace")
    resolved = (root / p).resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ConfigError("Runtime path escapes the offline workspace")
    return str(resolved)


def _rules(raw):
    r = _mapping(raw, {f.name for f in fields(EngineRules)}, 'engine rules')
    for key in ('dca_levels_pct', 'tp_schedule_pct', 'directions'):
        if not isinstance(r[key], list):
            raise ConfigError(f"Expected list for {key}")
    rules = EngineRules.from_dict(r)
    for key in ('initial_size_usdt', 'sl_pct'):
        _number(r[key], key, strict=True)
    for key in ('dca_addition_usdt', 'entry_offset_pct', 'cooldown_hours'):
        _number(r[key], key)
    for key in ('allow_stacking', 'cooldown_chain'):
        _bool(r[key], key)
    for key in ('dca_levels_pct', 'tp_schedule_pct'):
        for value in r[key]:
            if _number(value, key, strict=True) >= 100:
                raise ConfigError(f"{key} must be below 100")
    if rules.sl_pct >= 100 or rules.entry_offset_pct >= 100:
        raise ConfigError("Percentage must be below 100")
    if len(rules.dca_levels_pct) > 4 or len(rules.tp_schedule_pct) != len(rules.dca_levels_pct) + 1:
        raise ConfigError("Invalid TP schedule or DCA level count")
    if rules.dca_levels_pct and rules.dca_addition_usdt <= 0:
        raise ConfigError("DCA requires a positive addition size")
    if sorted(set(rules.dca_levels_pct)) != list(rules.dca_levels_pct):
        raise ConfigError("DCA levels must be strictly increasing")
    if (rules.entry_order_type != 'LIMIT' or rules.tp_order_type not in ('limit', 'market')
            or rules.tp_sl_basis not in ('fill', 'signal')):
        raise ConfigError("Unsupported order rules")
    if not rules.directions or any(d not in ('LONG', 'SHORT') for d in rules.directions):
        raise ConfigError("Invalid direction allowlist")
    return rules


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_demo_config(path=PROJECT_ROOT / "config/config.example.yaml",
                     workspace=PROJECT_ROOT / "example-data"):
    root = Path(workspace).resolve()
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read demo configuration: {exc}") from exc
    raw = _mapping(raw, {'mode', 'primary_symbol', 'timeframe', 'control_path',
                        'trigger', 'csv_columns', 'markets'}, 'configuration')
    if raw['mode'] != 'offline' or raw['timeframe'] != '1h':
        raise ConfigError("Only offline hourly configuration is supported")
    expected = {'ETHUSDT': 'supertrend', 'BTCUSDT': 'ml'}
    if raw['primary_symbol'] not in expected:
        raise ConfigError("Unknown primary symbol")
    control_path = _path(raw['control_path'], root)
    trigger = TriggerConfig(**_mapping(raw['trigger'], {f.name for f in fields(TriggerConfig)}, 'trigger'))
    if trigger.mode not in ('scheduler', 'file_watch') or _number(trigger.buffer_minutes, 'buffer_minutes') >= 60:
        raise ConfigError("Invalid trigger settings")
    _integer(trigger.file_watch_poll_seconds, 'file_watch_poll_seconds', 1)
    cols = CsvColumnsConfig(**_mapping(raw['csv_columns'], {f.name for f in fields(CsvColumnsConfig)}, 'csv_columns'))
    if any(not isinstance(v, str) or not v for v in vars(cols).values()):
        raise ConfigError("CSV columns must be nonempty strings")
    if len(set(vars(cols).values())) != len(vars(cols)):
        raise ConfigError("CSV columns must be distinct")
    markets = {}
    paths = [control_path]
    for symbol, item in _mapping(raw['markets'], set(expected), 'markets').items():
        m = _mapping(item, {'csv_path', 'csv_lookback_rows', 'ledger_path', 'logging', 'candles', 'engines'}, symbol)
        csv_path = _path(m['csv_path'], root)
        ledger_path = _path(m['ledger_path'], root)
        output_path = _path(_mapping(m['logging'], {'output_path'}, 'logging')['output_path'], root)
        candles = _mapping(m['candles'], {'path', 'history_candles', 'data_source'}, 'candles')
        if candles['data_source'] != 'synthetic':
            raise ConfigError("Only synthetic candle sources are supported")
        candle_path = _path(candles['path'], root)
        history = _integer(candles['history_candles'], 'history_candles', 400)
        eid = expected[symbol]
        engine = _mapping(_mapping(m['engines'], {eid}, 'engines')[eid], {'enabled', 'params', 'rules'}, eid)
        params = _mapping(engine['params'], {'model_dir', 'long_threshold', 'short_threshold', 'monthly_pause'} if eid == 'ml' else set(), 'params').copy()
        if eid == 'ml':
            for key in ('long_threshold', 'short_threshold'):
                _number(params[key], key, strict=True)
            validate_ml_thresholds(params['long_threshold'], params['short_threshold'])
            _bool(params['monthly_pause'], 'monthly_pause')
            params['model_dir'] = _path(params['model_dir'], root)
            paths.append(params['model_dir'])
        paths.extend([csv_path, ledger_path, output_path, candle_path])
        markets[symbol] = DemoMarketConfig(
            symbol, raw['timeframe'], csv_path, cols,
            _integer(m['csv_lookback_rows'], 'csv_lookback_rows', 2), trigger,
            ledger_path, DemoLoggingConfig(output_path),
            CandlesConfig(candle_path, history, 'synthetic'),
            {eid: DemoEngineConfig(_bool(engine['enabled'], 'enabled'), params, _rules(engine['rules']))},
        )
    if len(paths) != len(set(paths)):
        raise ConfigError("Offline runtime paths must be distinct")
    return DemoConfig(raw['primary_symbol'], control_path, markets)
