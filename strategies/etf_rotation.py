"""
Transparent, parameter-light A-share ETF strategies.
Every strategy MUST be strictly causal: target weights at row `t` may ONLY depend
on data at index <= `t`. No lookahead peeking allowed.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd


def dual_momentum_safe(
    panel: dict[str, pd.DataFrame],
    risk_tickers: list[str],
    defensive_ticker: str,
    mom_window: int = 20,
    ma_window: int = 60,
    min_mom: float = 0.0,
) -> pd.DataFrame:
    """
    Classic Dual Momentum (Absolute + Relative Momentum) with bond safety switch.
    - Rank risk ETFs by trailing `mom_window` return (using hfq adjusted close).
    - Pick the #1 ETF ONLY if its trailing return > `min_mom` AND price > MA(`ma_window`).
    - Otherwise hold 100% in `defensive_ticker` (国债ETF).
    """
    close = panel["close_hfq"]
    mom = close[risk_tickers].pct_change(mom_window)
    ma = close[risk_tickers].rolling(ma_window).mean()
    trend_ok = close[risk_tickers] > ma

    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for i in range(len(close)):
        if i < max(mom_window, ma_window):
            weights.iat[i, weights.columns.get_loc(defensive_ticker)] = 1.0
            continue
        row_mom = mom.iloc[i]
        row_ok = trend_ok.iloc[i]
        eligible = row_mom[(row_mom > min_mom) & row_ok].dropna()
        if eligible.empty:
            weights.iat[i, weights.columns.get_loc(defensive_ticker)] = 1.0
        else:
            best = eligible.idxmax()
            weights.iat[i, weights.columns.get_loc(best)] = 1.0
    return weights


def vol_adjusted_momentum(
    panel: dict[str, pd.DataFrame],
    risk_tickers: list[str],
    defensive_ticker: str,
    mom_window: int = 20,
    vol_window: int = 20,
    ma_window: int = 60,
) -> pd.DataFrame:
    """
    Volatility-Adjusted Momentum (Sharpe-like ranking).
    - Score = trailing return / trailing annualized volatility.
    - Penalizes overheating high-volatility bubbles; favors smooth uptrends.
    - Switches 100% to `defensive_ticker` if no risk ETF has positive score & uptrend.
    """
    close = panel["close_hfq"]
    daily_ret = close[risk_tickers].pct_change()
    mom = close[risk_tickers].pct_change(mom_window)
    vol = daily_ret.rolling(vol_window).std() * np.sqrt(252.0)
    score = mom / vol.replace(0.0, np.nan)
    trend_ok = close[risk_tickers] > close[risk_tickers].rolling(ma_window).mean()

    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    warmup = max(mom_window, vol_window, ma_window)
    for i in range(len(close)):
        if i < warmup:
            weights.iat[i, weights.columns.get_loc(defensive_ticker)] = 1.0
            continue
        row_score = score.iloc[i]
        row_ok = trend_ok.iloc[i]
        eligible = row_score[(row_score > 0.0) & row_ok].dropna()
        if eligible.empty:
            weights.iat[i, weights.columns.get_loc(defensive_ticker)] = 1.0
        else:
            best = eligible.idxmax()
            weights.iat[i, weights.columns.get_loc(best)] = 1.0
    return weights


def trend_multi_asset(
    panel: dict[str, pd.DataFrame],
    risk_tickers: list[str],
    defensive_ticker: str,
    ma_window: int = 60,
    vol_window: int = 20,
    max_ann_vol: float = 0.35,
) -> pd.DataFrame:
    """
    Diversified Multi-Asset Trend + Volatility Cap.
    - Each risk ETF gets 1/N weight if price > MA(`ma_window`) and trailing vol < `max_ann_vol`.
    - Any unallocated capital parks safely in `defensive_ticker`.
    """
    close = panel["close_hfq"]
    ma = close[risk_tickers].rolling(ma_window).mean()
    ann_vol = close[risk_tickers].pct_change().rolling(vol_window).std() * np.sqrt(252.0)
    active = (close[risk_tickers] > ma) & (ann_vol < max_ann_vol)

    slot = 1.0 / len(risk_tickers)
    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    warmup = max(ma_window, vol_window)
    for i in range(len(close)):
        if i < warmup:
            weights.iat[i, weights.columns.get_loc(defensive_ticker)] = 1.0
            continue
        used = 0.0
        for code in risk_tickers:
            if bool(active.iloc[i][code]):
                weights.iat[i, weights.columns.get_loc(code)] = slot
                used += slot
        weights.iat[i, weights.columns.get_loc(defensive_ticker)] = max(0.0, 1.0 - used)
    return weights


def trend_biweekly_safe(
    panel: dict[str, pd.DataFrame],
    risk_tickers: list[str],
    defensive_ticker: str,
    ma_window: int = 60,
    vol_window: int = 20,
    max_ann_vol: float = 0.35,
) -> pd.DataFrame:
    """
    Semi-Monthly Multi-Asset Trend + Volatility Cap (C-Class 7-day-hold friendly).
    - Recomputes target allocation ONLY twice per month (first trading day on/after the 1st and 15th).
    - Start-date invariant & strictly causal: between checkpoints, carries forward prior target weights.
    - Guarantees ~14+ calendar days between normal rebalances (zero 1.5% C-class penalty fees).
    - Each risk ETF gets 1/N weight if price > MA(`ma_window`) and trailing vol < `max_ann_vol`;
      unallocated weight parks safely in `defensive_ticker` (国债ETF).
    """
    daily_w = trend_multi_asset(
        panel=panel,
        risk_tickers=risk_tickers,
        defensive_ticker=defensive_ticker,
        ma_window=ma_window,
        vol_window=vol_window,
        max_ann_vol=max_ann_vol,
    )
    dates = daily_w.index
    weights = pd.DataFrame(0.0, index=dates, columns=daily_w.columns)
    warmup = max(ma_window, vol_window)
    last_w = pd.Series(0.0, index=daily_w.columns)
    last_w[defensive_ticker] = 1.0

    for i in range(len(daily_w)):
        if i < warmup:
            weights.iloc[i] = last_w
            continue
        cur_d = dates[i]
        prev_d = dates[i - 1]
        is_month_start = (cur_d.year, cur_d.month) != (prev_d.year, prev_d.month)
        is_mid_month = (cur_d.year, cur_d.month) == (prev_d.year, prev_d.month) and prev_d.day < 15 <= cur_d.day
        if i == warmup or is_month_start or is_mid_month:
            last_w = daily_w.iloc[i].copy()
        weights.iloc[i] = last_w
    return weights


def trend_monthly_safe(
    panel: dict[str, pd.DataFrame],
    risk_tickers: list[str],
    defensive_ticker: str,
    ma_window: int = 60,
    vol_window: int = 20,
    max_ann_vol: float = 0.35,
) -> pd.DataFrame:
    """
    Monthly Multi-Asset Trend + Volatility Cap (Ultra low-turnover for beginners).
    - Recomputes target allocation ONLY on the 1st trading day of each calendar month.
    - Guarantees ~30 calendar days holding (zero C-class redemption penalty, minimal screen time).
    """
    daily_w = trend_multi_asset(
        panel=panel,
        risk_tickers=risk_tickers,
        defensive_ticker=defensive_ticker,
        ma_window=ma_window,
        vol_window=vol_window,
        max_ann_vol=max_ann_vol,
    )
    dates = daily_w.index
    weights = pd.DataFrame(0.0, index=dates, columns=daily_w.columns)
    warmup = max(ma_window, vol_window)
    last_w = pd.Series(0.0, index=daily_w.columns)
    last_w[defensive_ticker] = 1.0

    for i in range(len(daily_w)):
        if i < warmup:
            weights.iloc[i] = last_w
            continue
        cur_d = dates[i]
        prev_d = dates[i - 1]
        is_month_start = (cur_d.year, cur_d.month) != (prev_d.year, prev_d.month)
        if i == warmup or is_month_start:
            last_w = daily_w.iloc[i].copy()
        weights.iloc[i] = last_w
    return weights


def hs300_buy_and_hold(
    panel: dict[str, pd.DataFrame],
    risk_tickers: list[str],
    defensive_ticker: str,
    benchmark: str = "510300",
) -> pd.DataFrame:
    """Passive Buy-and-Hold HS300 ETF benchmark for honest comparison."""
    close = panel["close_hfq"]
    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    weights[benchmark] = 1.0
    return weights


STRATEGY_REGISTRY: dict[str, dict[str, Any]] = {
    "dual_momentum_safe": {
        "fn": dual_momentum_safe,
        "default_params": {"mom_window": 20, "ma_window": 60, "min_mom": 0.0},
        "label": "双动量避险轮动 (20日动量+60日趋势)",
    },
    "vol_adjusted_momentum": {
        "fn": vol_adjusted_momentum,
        "default_params": {"mom_window": 20, "vol_window": 20, "ma_window": 60},
        "label": "波动率调整动量轮动 (夏普排序+趋势过滤)",
    },
    "trend_multi_asset": {
        "fn": trend_multi_asset,
        "default_params": {"ma_window": 60, "vol_window": 20, "max_ann_vol": 0.35},
        "label": "多资产分散趋势择时 (日频检查)",
    },
    "trend_biweekly_safe": {
        "fn": trend_biweekly_safe,
        "default_params": {"ma_window": 60, "vol_window": 20, "max_ann_vol": 0.35},
        "label": "半月多资产趋势避险 (60日均线+波动上限+每月1日/15日调仓)",
    },
    "trend_monthly_safe": {
        "fn": trend_monthly_safe,
        "default_params": {"ma_window": 60, "vol_window": 20, "max_ann_vol": 0.35},
        "label": "月度多资产趋势避险 (60日均线+波动上限+每月首个交易日调仓)",
    },
    "hs300_buy_and_hold": {
        "fn": hs300_buy_and_hold,
        "default_params": {"benchmark": "510300"},
        "label": "沪深300买入持有基准",
    },
}


def compute_target_weights(
    strategy_name: str,
    panel: dict[str, pd.DataFrame],
    risk_tickers: list[str],
    defensive_ticker: str,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    if strategy_name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy: {strategy_name}. Choices: {list(STRATEGY_REGISTRY)}")
    spec = STRATEGY_REGISTRY[strategy_name]
    merged_params = dict(spec["default_params"])
    if params:
        merged_params.update(params)
    fn: Callable[..., pd.DataFrame] = spec["fn"]
    return fn(panel, risk_tickers=risk_tickers, defensive_ticker=defensive_ticker, **merged_params)
