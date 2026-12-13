"""
Pure deterministic daily live/paper runner (ZERO AI calls).
Pipeline:
  1. Optionally fetch latest A-share ETF data (with live intraday quote at 14:35)
  2. Compute approved strategy target weights from pure code
  3. Pass proposed rebalance through locked risk/gate.py firewall
  4. Update dual paper ledgers: state/ledger_100k.json & state/ledger_300.json
  5. Send clear WeChat notification via PushPlus (and save local preview)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.fetch import fetch_all, load_panel, load_universe
from notify.wechat import load_local_env, send_wechat
from risk.gate import RiskDecision, RiskLimits, evaluate_pre_trade
from strategies.etf_rotation import STRATEGY_REGISTRY, compute_target_weights

STATE_DIR = ROOT_DIR / "state"
ACTIVE_STRATEGY_PATH = STATE_DIR / "active_strategy.json"
LEDGER_100K_PATH = STATE_DIR / "ledger_100k.json"
LEDGER_300_PATH = STATE_DIR / "ledger_300.json"


def load_active_strategy() -> dict[str, Any]:
    if not ACTIVE_STRATEGY_PATH.exists():
        raise FileNotFoundError(
            f"Missing {ACTIVE_STRATEGY_PATH}. Run backtest & verifier first to approve a strategy."
        )
    return json.loads(ACTIVE_STRATEGY_PATH.read_text(encoding="utf-8"))


def _init_ledger(name: str, initial_capital: float, tickers: list[str], start_date: str) -> dict[str, Any]:
    return {
        "name": name,
        "initial_capital": float(initial_capital),
        "created_at": start_date,
        "last_run_date": None,
        "last_rebalance_date": None,
        "cash": float(initial_capital),
        "hfq_units": {c: 0.0 for c in tickers},
        "hold_start_dates": {c: None for c in tickers},
        "last_equity": float(initial_capital),
        "peak_equity": float(initial_capital),
        "drawdown_pct": 0.0,
        "daily_return_pct": 0.0,
        "total_fees_rmb": 0.0,
        "trade_history": [],
        "equity_history": [],
    }


def load_or_create_ledger(path: Path, name: str, initial_capital: float, tickers: list[str], today_str: str) -> dict[str, Any]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        for c in tickers:
            data["hfq_units"].setdefault(c, 0.0)
            data["hold_start_dates"].setdefault(c, None)
        return data
    return _init_ledger(name, initial_capital, tickers, today_str)


def _mark_ledger(
    ledger: dict[str, Any],
    close_hfq_row: pd.Series,
    latest_date_str: str,
    trade_mode: str,
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Compute mark-to-market equity, per-ticker values, and current weights."""
    pos_vals: dict[str, float] = {}
    for code, units in ledger["hfq_units"].items():
        px = float(close_hfq_row[code])
        pos_vals[code] = max(0.0, float(units) * px)
    equity = float(ledger["cash"]) + sum(pos_vals.values())
    weights = {c: (v / equity if equity > 0 else 0.0) for c, v in pos_vals.items()}
    return equity, pos_vals, weights


def _execute_rebalance_on_ledger(
    ledger: dict[str, Any],
    target_weights: dict[str, float],
    close_raw_row: pd.Series,
    close_hfq_row: pd.Series,
    latest_date_str: str,
    trade_mode: str,
    slippage_bps: float = 5.0,
) -> list[dict[str, Any]]:
    """Simulate executing the approved rebalance on the paper ledger."""
    slip = slippage_bps / 1e4
    equity, pos_vals, cur_weights = _mark_ledger(ledger, close_hfq_row, latest_date_str, trade_mode)
    max_diff = max(abs(target_weights.get(c, 0.0) - cur_weights.get(c, 0.0)) for c in ledger["hfq_units"])
    if max_diff < 0.05:
        return []

    executed: list[dict[str, Any]] = []
    tickers = list(ledger["hfq_units"].keys())

    # 1. Sells first
    for c in tickers:
        cur_val = pos_vals[c]
        tgt_val = target_weights.get(c, 0.0) * equity
        sell_val = cur_val - tgt_val
        if sell_val <= 1.0 or ledger["hfq_units"][c] <= 1e-12:
            continue
        if trade_mode == "c_class" and sell_val < 10.0 and tgt_val > 1.0:
            continue

        px_hfq = float(close_hfq_row[c])
        px_raw = float(close_raw_row[c])
        if tgt_val <= 1.0:
            units_sold = ledger["hfq_units"][c]
            gross = units_sold * px_hfq
        else:
            units_sold = min(ledger["hfq_units"][c], sell_val / px_hfq)
            gross = units_sold * px_hfq

        start_s = ledger["hold_start_dates"].get(c)
        hold_days = (
            (datetime.strptime(latest_date_str, "%Y-%m-%d").date() - datetime.strptime(start_s, "%Y-%m-%d").date()).days
            if start_s
            else 999
        )
        if trade_mode == "c_class":
            comm = gross * 0.015 if hold_days < 7 else 0.0
        elif trade_mode == "etf_no_min5":
            comm = gross * 0.0001
        else:
            comm = max(5.0, gross * 0.00025)
        slip_cost = gross * slip
        proceeds = max(0.0, gross - slip_cost - comm)

        ledger["hfq_units"][c] = max(0.0, ledger["hfq_units"][c] - units_sold)
        if ledger["hfq_units"][c] < 1e-9:
            ledger["hfq_units"][c] = 0.0
            ledger["hold_start_dates"][c] = None
        ledger["cash"] += proceeds
        ledger["total_fees_rmb"] = round(ledger["total_fees_rmb"] + comm + slip_cost, 4)

        tr = {
            "date": latest_date_str,
            "ticker": c,
            "side": "SELL",
            "raw_price": round(px_raw, 4),
            "amount_rmb": round(gross, 2),
            "fee_rmb": round(comm + slip_cost, 4),
            "hold_days": hold_days,
        }
        executed.append(tr)
        ledger["trade_history"].append(tr)

    # 2. Buys second
    equity, pos_vals, _ = _mark_ledger(ledger, close_hfq_row, latest_date_str, trade_mode)
    needs = []
    for c in tickers:
        tgt_val = target_weights.get(c, 0.0) * equity
        need = tgt_val - pos_vals[c]
        if need > 1.0:
            needs.append((c, need))
    total_need = sum(x[1] for x in needs)

    for c, need in needs:
        if ledger["cash"] <= 1.0 or total_need <= 0:
            break
        budget = min(need, ledger["cash"] * (need / total_need))
        px_hfq = float(close_hfq_row[c])
        px_raw = float(close_raw_row[c])

        if trade_mode == "c_class":
            if budget < 10.0:
                continue
            spend = min(budget, ledger["cash"])
            slip_cost = spend * slip
            eff = max(0.0, spend - slip_cost)
            units = eff / px_hfq
            ledger["cash"] -= spend
            ledger["hfq_units"][c] += units
            if ledger["hold_start_dates"].get(c) is None:
                ledger["hold_start_dates"][c] = latest_date_str
            ledger["total_fees_rmb"] = round(ledger["total_fees_rmb"] + slip_cost, 4)
            tr = {
                "date": latest_date_str,
                "ticker": c,
                "side": "BUY",
                "raw_price": round(px_raw, 4),
                "amount_rmb": round(spend, 2),
                "fee_rmb": round(slip_cost, 4),
                "hold_days": 0,
            }
            executed.append(tr)
            ledger["trade_history"].append(tr)
        else:
            est_comm = 5.0 if trade_mode == "etf_min5" else budget * 0.0001
            avail = min(budget, ledger["cash"]) - est_comm
            lot_cost = px_raw * 100.0 * (1.0 + slip)
            lots = int(avail // lot_cost) if avail > 0 and lot_cost > 0 else 0
            if lots <= 0:
                continue
            gross = lots * 100.0 * px_raw
            slip_cost = gross * slip
            comm = max(5.0, gross * 0.00025) if trade_mode == "etf_min5" else gross * 0.0001
            outflow = gross + slip_cost + comm
            if outflow > ledger["cash"]:
                continue
            ledger["cash"] -= outflow
            ledger["hfq_units"][c] += gross / px_hfq
            if ledger["hold_start_dates"].get(c) is None:
                ledger["hold_start_dates"][c] = latest_date_str
            ledger["total_fees_rmb"] = round(ledger["total_fees_rmb"] + comm + slip_cost, 4)
            tr = {
                "date": latest_date_str,
                "ticker": c,
                "side": "BUY",
                "raw_price": round(px_raw, 4),
                "amount_rmb": round(gross, 2),
                "lots": lots,
                "fee_rmb": round(comm + slip_cost, 4),
                "hold_days": 0,
            }
            executed.append(tr)
            ledger["trade_history"].append(tr)

    if executed:
        ledger["last_rebalance_date"] = latest_date_str
    return executed


def _refresh_ledger_stats(ledger: dict[str, Any], close_hfq_row: pd.Series, latest_date_str: str, trade_mode: str) -> None:
    equity, _, _ = _mark_ledger(ledger, close_hfq_row, latest_date_str, trade_mode)
    prev_eq = float(ledger.get("last_equity", ledger["initial_capital"]))
    if ledger.get("last_run_date") != latest_date_str:
        daily_ret = (equity / prev_eq - 1.0) if prev_eq > 0 else 0.0
    else:
        daily_ret = float(ledger.get("daily_return_pct", 0.0))

    peak = max(float(ledger.get("peak_equity", ledger["initial_capital"])), equity)
    dd = (equity / peak - 1.0) if peak > 0 else 0.0

    ledger["last_equity"] = round(equity, 2)
    ledger["peak_equity"] = round(peak, 2)
    ledger["drawdown_pct"] = round(dd, 6)
    ledger["daily_return_pct"] = round(daily_ret, 6)
    ledger["last_run_date"] = latest_date_str

    # Upsert daily equity snapshot
    hist = ledger.setdefault("equity_history", [])
    if hist and hist[-1]["date"] == latest_date_str:
        hist[-1]["equity"] = round(equity, 2)
    else:
        hist.append({"date": latest_date_str, "equity": round(equity, 2)})
    if len(hist) > 400:
        ledger["equity_history"] = hist[-400:]


def _format_wechat_message(
    latest_date_str: str,
    run_mode: str,
    strategy_cfg: dict[str, Any],
    universe: dict[str, Any],
    panel: dict[str, pd.DataFrame],
    decision_300: RiskDecision,
    trades_300: list[dict[str, Any]],
    ledger_300: dict[str, Any],
    ledger_100k: dict[str, Any],
    trade_mode: str,
    dry_run: bool,
) -> tuple[str, str]:
    asset_map = {a["code"]: a for a in universe["assets"]}
    close_hfq = panel["close_hfq"]
    close_raw = panel["close_raw"]
    mom20 = close_hfq.pct_change(20).iloc[-1]
    ma60 = close_hfq.rolling(60).mean().iloc[-1]
    last_hfq = close_hfq.iloc[-1]
    last_raw = close_raw.iloc[-1]

    has_action = len(trades_300) > 0
    is_halt = decision_300.status in ("CIRCUIT_BREAKER_HALT", "DATA_STALE")

    prefix = "[试运行] " if dry_run else ""
    if is_halt:
        title = f"{prefix}🛑风控告警｜A股ETF信号 ({latest_date_str})"
    elif has_action:
        title = f"{prefix}🔔调仓提醒｜15:00前操作 ({latest_date_str})"
    else:
        title = f"{prefix}✅无需操作｜A股ETF日报 ({latest_date_str})"

    status_cn = {
        "OK": "✅ 正常",
        "ADJUSTED_MIN_HOLD": "⏳ 持有未满7天已自动锁定（防1.5%惩罚费）",
        "DAILY_LOSS_GUARD": "⚠️ 单日波动保护（暂停新增风险仓位）",
        "CIRCUIT_BREAKER_HALT": "🛑 触发最大回撤熔断（已切防御，请人工检查）",
        "DATA_STALE": "🛑 行情数据过期，今日暂停调仓",
    }.get(decision_300.status, decision_300.status)

    target_parts = [
        f"{asset_map[c]['name']} {w * 100:.0f}%"
        for c, w in decision_300.adjusted_weights.items()
        if w >= 0.01
    ]
    lines = [
        f"**运行日期**：{latest_date_str}（{'14:35 盘尾信号' if run_mode == 'intraday' else '盘后结算'}）",
        f"**当前策略**：{strategy_cfg.get('label', strategy_cfg['strategy'])}",
        f"**目标配比**：{' + '.join(target_parts) if target_parts else '空仓现金'}（月度策略仅在每月首个交易日重算，其余时间安心持有不折腾）",
        f"**风控闸状态**：{status_cn}",
    ]
    if decision_300.reasons:
        lines.append("**风控提示**：" + "；".join(decision_300.reasons))

    lines += ["", "---", "### 🎯 今日 300 元实盘操作指引"]
    if has_action:
        if trade_mode == "c_class":
            lines.append("> ⏰ 请在 **今日 15:00 前** 打开支付宝 / 天天基金完成以下操作（10 秒搞定）：")
        else:
            lines.append("> ⏰ 请在 **今日 14:55 前** 打开券商 App 确认以下场内 ETF 操作：")
        for idx, tr in enumerate(trades_300, 1):
            a = asset_map[tr["ticker"]]
            verb = "卖出" if tr["side"] == "SELL" else "买入"
            if trade_mode == "c_class":
                lines.append(
                    f"{idx}. **{verb}**：`{a['c_class_code']}` **{a['c_class_name']}** —— 约 **{tr['amount_rmb']:.2f} 元**"
                )
            else:
                lots_txt = f"（{tr.get('lots', 1)} 手）" if tr["side"] == "BUY" else ""
                lines.append(
                    f"{idx}. **{verb}**：`{a['code']}` **{a['name']}** {lots_txt} —— 约 **{tr['amount_rmb']:.2f} 元**（参考价 {tr['raw_price']}）"
                )
        if trade_mode == "c_class":
            lines.append("\n💡 *小贴士：同基金公司可直接点“基金转换”；不同公司先卖出、资金到账后再买，系统已确保满 7 天 0 赎回费。*")
    else:
        # Show current holdings clearly
        held_desc = []
        for code, units in ledger_300["hfq_units"].items():
            val = units * float(last_hfq[code])
            if val > 1.0:
                a = asset_map[code]
                start_s = ledger_300["hold_start_dates"].get(code)
                days_held = (
                    (datetime.strptime(latest_date_str, "%Y-%m-%d").date() - datetime.strptime(start_s, "%Y-%m-%d").date()).days
                    if start_s
                    else 0
                )
                label = f"`{a['c_class_code']}` {a['c_class_name']}" if trade_mode == "c_class" else f"`{a['code']}` {a['name']}"
                held_desc.append(f"{label}（约 {val:.2f} 元，已持有 {days_held} 天）")
        if held_desc:
            lines.append("**今日无需任何操作**，直接划掉本消息即可。继续安心持有：")
            for h in held_desc:
                lines.append(f"- {h}")
        else:
            lines.append("**今日无需操作**，当前模拟账本为空仓现金状态。")

    # Dual ledger summary
    ret_300 = (ledger_300["last_equity"] / ledger_300["initial_capital"] - 1.0) * 100.0
    ret_100k = (ledger_100k["last_equity"] / ledger_100k["initial_capital"] - 1.0) * 100.0
    lines += [
        "",
        "---",
        "### 📊 双账本自动对账",
        f"- **300 元微型账本**：当前 **{ledger_300['last_equity']:.2f} 元**（累计 `{ret_300:+.2f}%`｜回撤 `{ledger_300['drawdown_pct'] * 100:.2f}%`｜累计费 `{ledger_300['total_fees_rmb']:.2f}` 元）",
        f"- **10 万元标准账本**：当前 **{ledger_100k['last_equity']:,.2f} 元**（累计 `{ret_100k:+.2f}%`｜回撤 `{ledger_100k['drawdown_pct'] * 100:.2f}%`）",
        "",
        "### 📈 5 只监测 ETF 最新状态",
        "| ETF | 现价 | 20日涨跌 | 60日趋势 |",
        "| :--- | ---: | ---: | :---: |",
    ]
    for a in universe["assets"]:
        c = a["code"]
        m20 = float(mom20[c]) * 100.0 if pd.notna(mom20[c]) else 0.0
        trend = "📈 强" if float(last_hfq[c]) > float(ma60[c]) else "📉 弱"
        lines.append(f"| {a['name']} (`{c}`) | {float(last_raw[c]):.3f} | {m20:+.1f}% | {trend} |")

    lines += [
        "",
        "---",
        "_本消息由纯确定性代码自动生成（0 AI 调用），仅用于模拟与流程验证，不构成投资建议，真钱操作请由本人最终确认。_",
    ]
    return title, "\n".join(lines)


def run_live(
    fetch: bool = False,
    include_intraday: bool = False,
    run_mode: str = "intraday",
    dry_run: bool = False,
    notify_only_on_change: bool = False,
) -> dict[str, Any]:
    load_local_env()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    universe = load_universe()
    strategy_cfg = load_active_strategy()
    trade_mode = os.environ.get("TRADE_MODE", strategy_cfg.get("trade_mode", "c_class")).strip() or "c_class"

    if fetch:
        # Daily live runs only need ~400 calendar days of lookback (fast ~3s on GitHub Actions)
        fast_start = (date.today() - timedelta(days=400)).strftime("%Y%m%d")
        fetch_all(start_date=fast_start, include_intraday=include_intraday)

    panel = load_panel(common_window_only=True)
    dates = panel["close_hfq"].index
    latest_dt = dates[-1].date()
    latest_date_str = str(latest_dt)
    today_date = date.today()

    tickers = [a["code"] for a in universe["assets"]]
    risk_tickers = [a["code"] for a in universe["assets"] if a["role"] == "risk"]
    defensive_ticker = universe["defensive_ticker"]

    # Pure deterministic strategy signal (zero AI)
    weights_df = compute_target_weights(
        strategy_name=strategy_cfg["strategy"],
        panel=panel,
        risk_tickers=risk_tickers,
        defensive_ticker=defensive_ticker,
        params=strategy_cfg.get("params"),
    )
    desired_weights = {c: float(weights_df.iloc[-1][c]) for c in tickers}

    close_hfq_row = panel["close_hfq"].iloc[-1]
    close_raw_row = panel["close_raw"].iloc[-1]
    prev_raw_row = panel["close_raw"].iloc[-2]
    today_ticker_returns = {
        c: (float(close_raw_row[c]) / float(prev_raw_row[c]) - 1.0) if float(prev_raw_row[c]) > 0 else 0.0
        for c in tickers
    }

    ledger_100k = load_or_create_ledger(LEDGER_100K_PATH, "10万标准模拟盘", 100000.0, tickers, latest_date_str)
    ledger_300 = load_or_create_ledger(LEDGER_300_PATH, "300元微型实盘映射", 300.0, tickers, latest_date_str)

    # Refresh mark-to-market stats BEFORE pre-trade risk evaluation
    _refresh_ledger_stats(ledger_100k, close_hfq_row, latest_date_str, trade_mode)
    _refresh_ledger_stats(ledger_300, close_hfq_row, latest_date_str, trade_mode)

    limits = RiskLimits(
        max_daily_loss_pct=float(strategy_cfg.get("max_daily_loss_pct", 0.02)),
        max_drawdown_halt_pct=float(strategy_cfg.get("max_drawdown_halt_pct", 0.15)),
        min_hold_calendar_days=int(strategy_cfg.get("min_hold_calendar_days", 7)),
    )

    _, _, cur_w_100k = _mark_ledger(ledger_100k, close_hfq_row, latest_date_str, trade_mode)
    _, _, cur_w_300 = _mark_ledger(ledger_300, close_hfq_row, latest_date_str, trade_mode)

    decision_100k = evaluate_pre_trade(
        desired_weights=desired_weights,
        current_weights=cur_w_100k,
        hold_start_dates=ledger_100k["hold_start_dates"],
        defensive_ticker=defensive_ticker,
        today_date=today_date,
        latest_data_date=latest_dt,
        daily_return_pct=ledger_100k["daily_return_pct"],
        current_drawdown_pct=ledger_100k["drawdown_pct"],
        today_ticker_returns=today_ticker_returns,
        trade_mode=trade_mode,
        limits=limits,
    )
    decision_300 = evaluate_pre_trade(
        desired_weights=desired_weights,
        current_weights=cur_w_300,
        hold_start_dates=ledger_300["hold_start_dates"],
        defensive_ticker=defensive_ticker,
        today_date=today_date,
        latest_data_date=latest_dt,
        daily_return_pct=ledger_300["daily_return_pct"],
        current_drawdown_pct=ledger_300["drawdown_pct"],
        today_ticker_returns=today_ticker_returns,
        trade_mode=trade_mode,
        limits=limits,
    )

    trades_100k: list[dict[str, Any]] = []
    trades_300: list[dict[str, Any]] = []
    # Idempotency: do not execute twice on the same trading date
    if decision_100k.approved and ledger_100k.get("last_rebalance_date") != latest_date_str:
        trades_100k = _execute_rebalance_on_ledger(
            ledger_100k, decision_100k.adjusted_weights, close_raw_row, close_hfq_row, latest_date_str, trade_mode
        )
    if decision_300.approved and ledger_300.get("last_rebalance_date") != latest_date_str:
        trades_300 = _execute_rebalance_on_ledger(
            ledger_300, decision_300.adjusted_weights, close_raw_row, close_hfq_row, latest_date_str, trade_mode
        )

    # Final mark-to-market after execution
    _refresh_ledger_stats(ledger_100k, close_hfq_row, latest_date_str, trade_mode)
    _refresh_ledger_stats(ledger_300, close_hfq_row, latest_date_str, trade_mode)

    if not dry_run:
        LEDGER_100K_PATH.write_text(json.dumps(ledger_100k, ensure_ascii=False, indent=2), encoding="utf-8")
        LEDGER_300_PATH.write_text(json.dumps(ledger_300, ensure_ascii=False, indent=2), encoding="utf-8")

    title, body = _format_wechat_message(
        latest_date_str=latest_date_str,
        run_mode=run_mode,
        strategy_cfg=strategy_cfg,
        universe=universe,
        panel=panel,
        decision_300=decision_300,
        trades_300=trades_300,
        ledger_300=ledger_300,
        ledger_100k=ledger_100k,
        trade_mode=trade_mode,
        dry_run=dry_run,
    )

    should_push = (not notify_only_on_change) or bool(trades_300) or (decision_300.status in ("CIRCUIT_BREAKER_HALT", "DATA_STALE"))
    notify_res = {"sent": False, "skipped": True}
    if should_push:
        notify_res = send_wechat(title, body)
    else:
        print(f"[live] post_close 无调仓且无异常，跳过重复推送 ({latest_date_str})。")

    print("\n=== Live Run Summary ===")
    print(f"Date: {latest_date_str} | Mode: {trade_mode} | Risk: {decision_300.status} | DryRun: {dry_run}")
    print(f"Target weights (approved): {decision_300.adjusted_weights}")
    print(f"300 RMB ledger equity : {ledger_300['last_equity']:.2f} RMB | trades today: {len(trades_300)}")
    print(f"100k RMB ledger equity: {ledger_100k['last_equity']:,.2f} RMB | trades today: {len(trades_100k)}")
    return {"title": title, "trades_300": trades_300, "notify": notify_res}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic daily A-share ETF signal & WeChat notifier.")
    parser.add_argument("--fetch", action="store_true", help="Fetch latest market data before computing signals")
    parser.add_argument("--include-intraday", action="store_true", help="Include live Tencent intraday price (14:35 run)")
    parser.add_argument("--mode", choices=["intraday", "post_close"], default="intraday", help="Run phase label")
    parser.add_argument("--dry-run", action="store_true", help="Simulate without overwriting state/ ledger files")
    parser.add_argument(
        "--notify-only-on-change",
        action="store_true",
        help="Only push WeChat message if rebalance or circuit breaker triggers",
    )
    args = parser.parse_args()
    run_live(
        fetch=args.fetch,
        include_intraday=args.include_intraday,
        run_mode=args.mode,
        dry_run=args.dry_run,
        notify_only_on_change=args.notify_only_on_change,
    )


if __name__ == "__main__":
    main()
