from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pandas_ta as ta

warnings.filterwarnings("ignore")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for n in [1, 3, 6, 12, 24, 48]:
        df[f'return_{n}'] = df['close'].pct_change(n)

    for p in [7, 14, 21]:
        df[f'RSI_{p}'] = ta.rsi(df['close'], length=p)

    df['rsi_oversold']    = (df['RSI_14'] < 30).astype(int)
    df['rsi_overbought']  = (df['RSI_14'] > 70).astype(int)
    df['rsi_slope']       = df['RSI_14'] - df['RSI_14'].shift(3)
    df['rsi_divergence']  = df['RSI_14'] - df['RSI_7']
    df['rsi_extreme_low'] = (df['RSI_14'] < 20).astype(int)
    df['rsi_extreme_high'] = (df['RSI_14'] > 80).astype(int)
    df['rsi_midpoint']    = ((df['RSI_14'] > 45) & (df['RSI_14'] < 55)).astype(int)

    df['sma_10'] = df['close'].rolling(10).mean()
    df['sma_24'] = df['close'].rolling(24).mean()
    df['sma_50'] = df['close'].rolling(50).mean()
    df['ema_12'] = df['close'].ewm(span=12).mean()
    df['ema_26'] = df['close'].ewm(span=26).mean()

    df['price_vs_sma24'] = df['close'] / df['sma_24'] - 1
    df['price_vs_sma50'] = df['close'] / df['sma_50'] - 1

    df['macd']        = df['ema_12'] - df['ema_26']
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    df['macd_hist']   = df['macd'] - df['macd_signal']
    df['macd_cross']  = (
        np.sign(df['macd_hist']) != np.sign(df['macd_hist'].shift(1))
    ).astype(int)

    df['bb_upper']    = df['sma_24'] + 2 * df['close'].rolling(24).std()
    df['bb_lower']    = df['sma_24'] - 2 * df['close'].rolling(24).std()
    df['bb_position'] = (df['close'] - df['bb_lower']) / \
                        (df['bb_upper'] - df['bb_lower'] + 1e-8)
    df['bb_width']    = (df['bb_upper'] - df['bb_lower']) / df['sma_24']

    df['volatility']    = df['return_1'].rolling(24).std()
    df['volatility_48'] = df['return_1'].rolling(48).std()
    df['atr_14']        = ta.atr(df['high'], df['low'], df['close'], length=14)
    df['atr_ratio']     = df['atr_14'] / df['close']
    df['vol_regime']    = (
        df['volatility'] > df['volatility'].rolling(168).mean()
    ).astype(int)

    df['volume_sma_24']   = df['volume'].rolling(24).mean()
    df['volume_ratio']    = df['volume'] / (df['volume_sma_24'] + 1e-8)
    df['volume_spike']    = (df['volume_ratio'] > 2.0).astype(int)
    df['volume_change']   = df['volume'].pct_change(1)
    df['buy_pressure']    = (df['close'] - df['low']) / \
                             (df['high'] - df['low'] + 1e-8)
    df['volume_pressure'] = df['buy_pressure'] * df['volume_ratio']
    df['volume_accel']    = df['volume_ratio'] / (df['volume_ratio'].shift(3) + 1e-8)

    if 'taker_buy_base' in df.columns:
        df['taker_buy_pct']      = df['taker_buy_base'] / (df['volume'] + 1e-8)
        df['sell_vol']           = df['volume'] - df['taker_buy_base']
        df['buy_sell_imbalance'] = (df['taker_buy_base'] - df['sell_vol']) / \
                                    (df['volume'] + 1e-8)
        df['taker_buy_pct_mean'] = df['taker_buy_pct'].rolling(24).mean()
        df['taker_buy_pct_std']  = df['taker_buy_pct'].rolling(24).std()
        df['taker_buy_pct_z']    = (df['taker_buy_pct'] - df['taker_buy_pct_mean']) / \
                                    (df['taker_buy_pct_std'] + 1e-8)
        for lag in [1, 2, 3]:
            df[f'imbalance_lag_{lag}'] = df['buy_sell_imbalance'].shift(lag)

    if 'taker_buy_quote' in df.columns and 'quote_volume' in df.columns:
        df['buy_quote_pct']   = df['taker_buy_quote'] / (df['quote_volume'] + 1e-8)
        df['quote_vol_ratio'] = df['quote_volume'] / \
                                 (df['quote_volume'].rolling(24).mean() + 1e-8)

    if 'trades' in df.columns:
        df['trades_ratio']   = df['trades'] / (df['trades'].rolling(24).mean() + 1e-8)
        df['avg_trade_size'] = df['volume'] / (df['trades'] + 1e-8)
        df['avg_trade_z']    = (df['avg_trade_size'] - df['avg_trade_size'].rolling(168).mean()) / \
                                (df['avg_trade_size'].rolling(168).std() + 1e-8)

    df['range']             = (df['high'] - df['low']) / df['close']
    df['high_24']           = df['high'].rolling(24).max()
    df['low_24']            = df['low'].rolling(24).min()
    df['position_in_range'] = (df['close'] - df['low_24']) / \
                               (df['high_24'] - df['low_24'] + 1e-8)
    df['dist_from_high_24'] = (df['high_24'] - df['close']) / df['close']
    df['dist_from_low_24']  = (df['close'] - df['low_24'])  / df['close']
    df['near_high']         = (df['dist_from_high_24'] < 0.005).astype(int)
    df['near_low']          = (df['dist_from_low_24']  < 0.005).astype(int)

    df['close_vs_open'] = (df['close'] - df['open']) / df['open']
    df['high_vs_close'] = (df['high'] - df['close']) / df['close']
    df['low_vs_close']  = (df['close'] - df['low']) / df['close']

    df['momentum_6']  = df['close'] / df['close'].shift(6)  - 1
    df['momentum_12'] = df['close'] / df['close'].shift(12) - 1
    df['momentum_24'] = df['close'] / df['close'].shift(24) - 1

    df['return_sign']     = np.sign(df['return_1'])
    df['up_streak_count'] = (
        df['return_sign']
        .groupby((df['return_sign'] != df['return_sign'].shift()).cumsum())
        .cumcount()
    ) * (df['return_sign'] > 0).astype(int)

    df['hour']          = df.index.hour
    df['day_of_week']   = df.index.dayofweek
    df['is_us_hours']   = df['hour'].between(13, 21).astype(int)
    df['is_asia_hours'] = df['hour'].between(1, 8).astype(int)
    df['is_weekend']    = (df['day_of_week'] >= 5).astype(int)
    df['is_monday']     = (df['day_of_week'] == 0).astype(int)
    df['is_friday']     = (df['day_of_week'] == 4).astype(int)

    return df


def add_reference_features(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    c = ref['close']
    for n in [1, 2, 3, 6, 12]:
        df[f'btc_return_{n}'] = c.pct_change(n)
    for p in [7, 14, 21]:
        df[f'btc_rsi_{p}'] = ta.rsi(c, length=p)
    df['btc_volatility']   = c.pct_change(1).rolling(24).std()
    df['btc_volume_ratio'] = ref['volume'] / ref['volume'].rolling(24).mean()
    df['eth_btc_ratio']    = df['close'] / c
    df['eth_btc_momentum'] = df['eth_btc_ratio'].pct_change(6)
    df['btc_lead_1']       = c.pct_change(1).shift(1)
    df['btc_macd']         = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    df['btc_eth_agreement'] = (
        np.sign(df['btc_return_1']) == np.sign(df['return_1'])
    ).astype(int)
    return df


def add_candle_features(df: pd.DataFrame) -> pd.DataFrame:
    df['candle_body'] = abs(df['close'] - df['open']) / (df['close'] + 1e-8)
    df['upper_wick']  = (df['high'] - df[['open', 'close']].max(axis=1)) / (df['close'] + 1e-8)
    df['lower_wick']  = (df[['open', 'close']].min(axis=1) - df['low']) / (df['close'] + 1e-8)
    df['is_bullish']  = (df['close'] > df['open']).astype(int)
    df['wick_ratio']  = df['lower_wick'] / (df['upper_wick'] + 1e-8)

    df['bull_streak'] = (
        df['is_bullish']
        .groupby((df['is_bullish'] != df['is_bullish'].shift()).cumsum())
        .cumcount()
    ) * df['is_bullish']

    df['bear_streak'] = (
        (1 - df['is_bullish'])
        .groupby((df['is_bullish'] != df['is_bullish'].shift()).cumsum())
        .cumcount()
    ) * (1 - df['is_bullish'])

    df['bullish_engulf'] = (
        (df['close'] > df['open']) &
        (df['open'] < df['close'].shift(1)) &
        (df['close'] > df['open'].shift(1))
    ).astype(int)

    df['bearish_engulf'] = (
        (df['close'] < df['open']) &
        (df['open'] > df['close'].shift(1)) &
        (df['close'] < df['open'].shift(1))
    ).astype(int)

    return df


def add_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    adx = ta.adx(df['high'], df['low'], df['close'], length=14)
    df['adx']         = adx['ADX_14']
    df['adx_pos']     = adx['DMP_14']
    df['adx_neg']     = adx['DMN_14']
    df['is_trending'] = (df['adx'] > 25).astype(int)
    df['is_ranging']  = (df['adx'] < 20).astype(int)

    df['ema_9']     = df['close'].ewm(span=9).mean()
    df['ema_21']    = df['close'].ewm(span=21).mean()
    df['ema_cross'] = (df['ema_9'] > df['ema_21']).astype(int)
    df['ema_gap']   = (df['ema_9'] - df['ema_21']) / df['close']

    high_low_range   = df['high'].rolling(14).max() - df['low'].rolling(14).min()
    atr_sum          = df['atr_14'].rolling(14).sum()
    df['choppiness'] = 100 * np.log10(atr_sum / (high_low_range + 1e-8)) / np.log10(14)

    return df


def add_multitimeframe_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    agg_base = {'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'}
    agg_extra = {}
    if 'taker_buy_base' in df.columns:
        agg_extra['taker_buy_base'] = 'sum'
    if 'trades' in df.columns:
        agg_extra['trades'] = 'sum'
    if 'quote_volume' in df.columns:
        agg_extra['quote_volume'] = 'sum'

    df_4h = df.resample('4h').agg({**agg_base, **agg_extra})
    df_4h['rsi_4h']    = ta.rsi(df_4h['close'], length=14)
    df_4h['return_4h'] = df_4h['close'].pct_change(1)
    df_4h['ema12_4h']  = df_4h['close'].ewm(span=12).mean()
    df_4h['ema26_4h']  = df_4h['close'].ewm(span=26).mean()
    df_4h['macd_4h']   = df_4h['ema12_4h'] - df_4h['ema26_4h']
    df_4h['trend_4h']  = (df_4h['close'] > df_4h['close'].rolling(10).mean()).astype(int)
    if 'taker_buy_base' in df_4h.columns:
        df_4h['taker_buy_pct_4h'] = df_4h['taker_buy_base'] / (df_4h['volume'] + 1e-8)
    df_4h = df_4h.shift(1)

    df_1d = df.resample('1d').agg({**agg_base, **agg_extra})
    df_1d['rsi_1d']    = ta.rsi(df_1d['close'], length=14)
    df_1d['return_1d'] = df_1d['close'].pct_change(1)
    df_1d['return_3d'] = df_1d['close'].pct_change(3)
    df_1d['trend_1d']  = (df_1d['close'] > df_1d['close'].rolling(7).mean()).astype(int)
    df_1d['vol_1d']    = df_1d['return_1d'].rolling(7).std()
    if 'taker_buy_base' in df_1d.columns:
        df_1d['taker_buy_pct_1d'] = df_1d['taker_buy_base'] / (df_1d['volume'] + 1e-8)
    df_1d = df_1d.shift(1)

    mtf_4h_cols = ['rsi_4h', 'return_4h', 'macd_4h', 'trend_4h']
    mtf_1d_cols = ['rsi_1d', 'return_1d', 'return_3d', 'trend_1d', 'vol_1d']
    if 'taker_buy_pct_4h' in df_4h.columns:
        mtf_4h_cols.append('taker_buy_pct_4h')
    if 'taker_buy_pct_1d' in df_1d.columns:
        mtf_1d_cols.append('taker_buy_pct_1d')

    df = df.join(df_4h[mtf_4h_cols], how='left').ffill()
    df = df.join(df_1d[mtf_1d_cols], how='left').ffill()

    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    for lag in [1, 2, 3, 4, 5]:
        df[f'return_lag_{lag}'] = df['return_1'].shift(lag)
        df[f'rsi_lag_{lag}']    = df['RSI_14'].shift(lag)

    for lag in [1, 2, 3]:
        df[f'volume_lag_{lag}'] = df['volume_ratio'].shift(lag)

    df['return_mean_6']  = df['return_1'].rolling(6).mean()
    df['return_mean_12'] = df['return_1'].rolling(12).mean()
    df['return_std_6']   = df['return_1'].rolling(6).std()
    df['rsi_change_1']   = df['RSI_14'].diff(1)
    df['rsi_change_3']   = df['RSI_14'].diff(3)
    df['rsi_mean_6']     = df['RSI_14'].rolling(6).mean()
    df['volume_mean_6']  = df['volume_ratio'].rolling(6).mean()

    if 'taker_buy_pct' in df.columns:
        for lag in [1, 2, 3]:
            df[f'taker_buy_lag_{lag}'] = df['taker_buy_pct'].shift(lag)
        df['taker_buy_mean_6'] = df['taker_buy_pct'].rolling(6).mean()

    if 'buy_sell_imbalance' in df.columns:
        df['imbalance_mean_6'] = df['buy_sell_imbalance'].rolling(6).mean()

    return df


base_features = [
    'return_1', 'return_3', 'return_6', 'return_12', 'return_24', 'return_48',
    'RSI_7', 'RSI_14', 'RSI_21',
    'rsi_oversold', 'rsi_overbought', 'rsi_slope', 'rsi_divergence',
    'rsi_extreme_low', 'rsi_extreme_high', 'rsi_midpoint',
    'price_vs_sma24', 'price_vs_sma50',
    'macd', 'macd_signal', 'macd_hist', 'macd_cross',
    'bb_position', 'bb_width',
    'volatility', 'volatility_48', 'atr_ratio', 'vol_regime',
    'volume_ratio', 'volume_spike', 'volume_change',
    'buy_pressure', 'volume_pressure', 'volume_accel',
    'range', 'position_in_range',
    'dist_from_high_24', 'dist_from_low_24', 'near_high', 'near_low',
    'close_vs_open', 'high_vs_close', 'low_vs_close',
    'momentum_6', 'momentum_12', 'momentum_24',
    'up_streak_count',
    'hour', 'day_of_week',
    'is_us_hours', 'is_asia_hours',
    'is_weekend', 'is_monday', 'is_friday',
]

candle_features = [
    'candle_body', 'upper_wick', 'lower_wick',
    'is_bullish', 'wick_ratio',
    'bull_streak', 'bear_streak',
    'bullish_engulf', 'bearish_engulf',
]

regime_features = [
    'adx', 'adx_pos', 'adx_neg',
    'is_trending', 'is_ranging',
    'ema_cross', 'ema_gap', 'choppiness',
]

mtf_features = [
    'rsi_4h', 'return_4h', 'macd_4h', 'trend_4h',
    'rsi_1d', 'return_1d', 'return_3d', 'trend_1d', 'vol_1d',
]

lag_features = [
    'return_lag_1', 'return_lag_2', 'return_lag_3', 'return_lag_4', 'return_lag_5',
    'rsi_lag_1', 'rsi_lag_2', 'rsi_lag_3', 'rsi_lag_4', 'rsi_lag_5',
    'volume_lag_1', 'volume_lag_2', 'volume_lag_3',
    'return_mean_6', 'return_mean_12', 'return_std_6',
    'rsi_change_1', 'rsi_change_3', 'rsi_mean_6',
    'volume_mean_6',
]

orderflow_features = [
    'taker_buy_pct', 'buy_sell_imbalance', 'taker_buy_pct_z',
    'taker_buy_pct_mean', 'taker_buy_pct_std',
    'imbalance_lag_1', 'imbalance_lag_2', 'imbalance_lag_3',
    'buy_quote_pct', 'quote_vol_ratio', 'trades_ratio',
    'avg_trade_size', 'avg_trade_z',
    'taker_buy_lag_1', 'taker_buy_lag_2', 'taker_buy_lag_3',
    'taker_buy_mean_6', 'imbalance_mean_6',
    'taker_buy_pct_4h', 'taker_buy_pct_1d',
]

FEATURES_ALL = (
    base_features + mtf_features + regime_features +
    candle_features + lag_features + orderflow_features
)

REFERENCE_FEATURES = [
    'btc_return_1', 'btc_return_2', 'btc_return_3', 'btc_return_6', 'btc_return_12',
    'btc_rsi_7', 'btc_rsi_14', 'btc_rsi_21', 'btc_volatility', 'btc_volume_ratio',
    'btc_macd', 'eth_btc_ratio', 'eth_btc_momentum', 'btc_lead_1', 'btc_eth_agreement',
]

MODEL_FEATURES = [
    'return_1',
    'return_3',
    'return_6',
    'return_12',
    'return_24',
    'return_48',
    'RSI_7',
    'RSI_14',
    'RSI_21',
    'rsi_oversold',
    'rsi_overbought',
    'rsi_slope',
    'rsi_divergence',
    'price_vs_sma24',
    'price_vs_sma50',
    'macd',
    'macd_signal',
    'macd_hist',
    'macd_cross',
    'bb_position',
    'bb_width',
    'volatility',
    'volatility_48',
    'atr_ratio',
    'vol_regime',
    'volume_ratio',
    'volume_spike',
    'volume_change',
    'buy_pressure',
    'volume_pressure',
    'range',
    'position_in_range',
    'hour',
    'day_of_week',
    'is_us_hours',
    'is_asia_hours',
    'is_weekend',
    'is_monday',
    'is_friday',
    'btc_return_1',
    'btc_return_3',
    'btc_return_6',
    'btc_rsi_14',
    'btc_volatility',
    'btc_volume_ratio',
    'btc_return_2',
    'btc_return_12',
    'btc_rsi_7',
    'btc_rsi_21',
    'btc_macd',
    'eth_btc_ratio',
    'eth_btc_momentum',
    'btc_lead_1',
    'rsi_4h',
    'return_4h',
    'macd_4h',
    'trend_4h',
    'rsi_1d',
    'return_1d',
    'return_3d',
    'trend_1d',
    'vol_1d',
    'adx',
    'adx_pos',
    'adx_neg',
    'is_trending',
    'is_ranging',
    'ema_cross',
    'ema_gap',
    'choppiness',
    'candle_body',
    'upper_wick',
    'lower_wick',
    'is_bullish',
    'wick_ratio',
    'bull_streak',
    'bear_streak',
    'bullish_engulf',
    'bearish_engulf',
    'return_lag_1',
    'return_lag_2',
    'return_lag_3',
    'return_lag_4',
    'return_lag_5',
    'rsi_lag_1',
    'rsi_lag_2',
    'rsi_lag_3',
    'rsi_lag_4',
    'rsi_lag_5',
    'volume_lag_1',
    'volume_lag_2',
    'volume_lag_3',
    'return_mean_6',
    'return_mean_12',
    'return_std_6',
    'rsi_change_1',
    'rsi_change_3',
    'rsi_mean_6',
    'volume_mean_6',
    'close_vs_open',
    'high_vs_close',
    'low_vs_close',
    'momentum_6',
    'momentum_12',
    'momentum_24',
    'up_streak_count',
    'rsi_extreme_low',
    'rsi_extreme_high',
    'rsi_midpoint',
    'volume_accel',
    'btc_eth_agreement',
    'dist_from_high_24',
    'dist_from_low_24',
    'near_high',
    'near_low',
]

FEATURE_SETS = {
    "model_features": MODEL_FEATURES,
    "bot_all": FEATURES_ALL,
}

RAW_COLUMNS = ['open', 'high', 'low', 'close', 'volume',
               'quote_volume', 'trades', 'taker_buy_base', 'taker_buy_quote']


def get_features(df: pd.DataFrame) -> list:
    return [f for f in FEATURES_ALL if f in df.columns]


def build_all_features(raw: pd.DataFrame, ref: pd.DataFrame = None) -> pd.DataFrame:
    df = add_multitimeframe_features(raw)
    df = build_features(df)
    ref_frame = df if ref is None else ref.reindex(df.index)
    df = add_reference_features(df, ref_frame)
    df = add_candle_features(df)
    df = add_regime_features(df)
    df = add_lag_features(df)
    return df
