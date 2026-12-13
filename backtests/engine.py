"""
Realistic A-share ETF Backtest Engine.
Enforces:
  - Strict T+1 open execution (signal at day T close executes at day T+1 open)
  - A-share limit-up / limit-down execution blocks (10% / 20% ChiNext post-2020-08-24)
  - Halted-ticker protection (`is_trading` mask)
  - Minimum holding period guard (default 7 calendar days for C-class 0 redemption fee)
  - Three explicit cost models: c_class, etf_no_min5, etf_min5
  - 70% TRAIN / 30% UNTOUCHED OOS split
  - Mandatory append-only trial logging to reports/trials.csv
  - Standalone offline HTML report generator with inline SVG charts
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.fetch import load_panel, load_universe
from strategies.etf_rotation import STRATEGY_REGISTRY, compute_target_weights

REPORTS_DIR = ROOT_DIR / "reports"
TRIALS_CSV = REPORTS_DIR / "trials.csv"


@dataclass(frozen=True)
class CostConfig:
    mode: str  # "c_class" | "etf_no_min5" | "etf_min5"
    slippage_bps: float = 5.0
    min_hold_calendar_days: int = 7
    enforce_min_hold: bool = True
    c_class_annual_service_fee: float = 0.003  # 0.3% / year
    c_class_short_penalty: float = 0.015  # 1.5% if redeemed < 7 days
    c_class_min_order_rmb: float = 10.0


def _daily_limit_threshold(code: str, date: pd.Timestamp) -> float:
    # ChiNext ETF (159915) adopted 20% daily price limits on 2020-08-24
    if code == "159915" and date >= pd.Timestamp("2020-08-24"):
        return 0.195
    return 0.096


def _calc_commission(notional: float, side: str, hold_days: int, cfg: CostConfig) -> float:
    if notional <= 0:
        return 0.0
    if cfg.mode == "c_class":
        if side == "sell" and hold_days < cfg.min_hold_calendar_days:
            return notional * cfg.c_class_short_penalty
        return 0.0
    if cfg.mode == "etf_no_min5":
        return notional * 0.0001  # 万 1 免五
    if cfg.mode == "etf_min5":
        return max(5.0, notional * 0.00025)  # 万 2.5 最低 5 元
    raise ValueError(f"Unknown cost mode: {cfg.mode}")


def simulate_slice(
    panel: dict[str, pd.DataFrame],
    target_weights: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    initial_capital: float,
    cfg: CostConfig,
    rebalance_threshold: float = 0.05,
) -> dict[str, Any]:
    """
    Simulate trading on dates[start_idx:end_idx] using signals from day i-1 executed
    at day i OPEN price (strictly no peeking).
    """
    dates = panel["close_hfq"].index
    tickers = list(panel["close_hfq"].columns)
    open_raw = panel["open_raw"]
    close_raw = panel["close_raw"]
    open_hfq = panel["open_hfq"]
    close_hfq = panel["close_hfq"]
    is_trading = panel["is_trading"]

    cash = float(initial_capital)
    hfq_units: dict[str, float] = {c: 0.0 for c in tickers}
    last_buy_date: dict[str, pd.Timestamp | None] = {c: None for c in tickers}

    equity_rows: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    total_fees = 0.0
    blocked_events = 0
    slip = cfg.slippage_bps / 1e4

    for i in range(start_idx, end_idx):
        dt = dates[i]

        # 1) Execute signal generated at previous close (i - 1) at today's OPEN
        if i > start_idx:
            sig = target_weights.iloc[i - 1]

            # Mark portfolio value at today's open to compute target notional
            open_pos_val = {c: hfq_units[c] * float(open_hfq.iat[i, open_hfq.columns.get_loc(c)]) for c in tickers}
            open_equity = cash + sum(open_pos_val.values())

            # Check whether meaningful rebalance is needed
            desired_weights = {c: float(sig[c]) for c in tickers}
            current_weights = {c: (open_pos_val[c] / open_equity if open_equity > 0 else 0.0) for c in tickers}
            max_diff = max(abs(desired_weights[c] - current_weights[c]) for c in tickers)

            if max_diff >= rebalance_threshold:
                # SELL pass first (frees cash) — enforce per-ticker deadband unless exiting to 0
                for col_idx, c in enumerate(tickers):
                    cur_val = open_pos_val[c]
                    tgt_val = desired_weights[c] * open_equity
                    sell_val = cur_val - tgt_val
                    if sell_val <= 1e-6 or hfq_units[c] <= 1e-12:
                        continue
                    if tgt_val > 1e-6 and (sell_val / max(open_equity, 1e-9)) < rebalance_threshold:
                        continue
                    if cfg.mode == "c_class" and sell_val < cfg.c_class_min_order_rmb and tgt_val > 1e-6:
                        continue

                    # Guard 1: Trading availability
                    if not bool(is_trading.iat[i, col_idx]):
                        blocked_events += 1
                        continue
                    # Guard 2: Limit-down cannot sell
                    prev_c_raw = float(close_raw.iat[i - 1, col_idx])
                    cur_o_raw = float(open_raw.iat[i, col_idx])
                    lim = _daily_limit_threshold(c, dt)
                    if prev_c_raw > 0 and (cur_o_raw / prev_c_raw - 1.0) <= -lim:
                        blocked_events += 1
                        continue
                    # Guard 3: T+1 & min holding calendar days
                    buy_dt = last_buy_date[c]
                    hold_days = (dt - buy_dt).days if buy_dt is not None else 9999
                    if hold_days < 1:
                        blocked_events += 1
                        continue
                    if cfg.enforce_min_hold and hold_days < cfg.min_hold_calendar_days:
                        blocked_events += 1
                        continue

                    cur_o_hfq = float(open_hfq.iat[i, col_idx])
                    if cur_o_hfq <= 0 or cur_o_raw <= 0:
                        continue

                    # For on-exchange ETF modes, round sell to 100-share lots (unless closing full position)
                    if cfg.mode in ("etf_no_min5", "etf_min5") and tgt_val > 1e-6:
                        adj_ratio = cur_o_hfq / cur_o_raw
                        raw_shares_held = (hfq_units[c] * adj_ratio)
                        lots_to_sell = int((sell_val / cur_o_raw) // 100)
                        if lots_to_sell <= 0:
                            continue
                        raw_sell = min(raw_shares_held, lots_to_sell * 100.0)
                        gross_notional = raw_sell * cur_o_raw
                        units_sold = gross_notional / cur_o_hfq
                    else:
                        if tgt_val <= 1e-6:
                            units_sold = hfq_units[c]
                            gross_notional = units_sold * cur_o_hfq
                        else:
                            units_sold = min(hfq_units[c], sell_val / cur_o_hfq)
                            gross_notional = units_sold * cur_o_hfq

                    exec_notional = gross_notional * (1.0 - slip)
                    comm = _calc_commission(exec_notional, "sell", hold_days, cfg)
                    slip_cost = gross_notional * slip
                    proceeds = max(0.0, exec_notional - comm)

                    hfq_units[c] = max(0.0, hfq_units[c] - units_sold)
                    if hfq_units[c] < 1e-9:
                        hfq_units[c] = 0.0
                        last_buy_date[c] = None
                    cash += proceeds
                    total_fees += comm + slip_cost
                    trades.append(
                        {
                            "date": str(dt.date()),
                            "ticker": c,
                            "side": "SELL",
                            "raw_price": round(cur_o_raw, 4),
                            "notional": round(gross_notional, 2),
                            "fee": round(comm + slip_cost, 4),
                            "hold_days": hold_days,
                        }
                    )

                # BUY pass second
                # Recompute open equity after sells
                open_pos_val = {c: hfq_units[c] * float(open_hfq.iat[i, open_hfq.columns.get_loc(c)]) for c in tickers}
                open_equity = cash + sum(open_pos_val.values())

                buy_needs = []
                for col_idx, c in enumerate(tickers):
                    tgt_val = desired_weights[c] * open_equity
                    need = tgt_val - open_pos_val[c]
                    if need > 1e-6 and (open_pos_val[c] <= 1e-6 or (need / max(open_equity, 1e-9)) >= rebalance_threshold):
                        buy_needs.append((col_idx, c, need))

                total_need = sum(x[2] for x in buy_needs)
                for col_idx, c, need in buy_needs:
                    if cash <= 1e-6 or total_need <= 0:
                        break
                    # Scale budget proportionally if cash is tight (e.g. a sell was blocked by min_hold)
                    alloc_budget = min(need, cash * (need / total_need))

                    # Guard 1: Trading availability
                    if not bool(is_trading.iat[i, col_idx]):
                        blocked_events += 1
                        continue
                    # Guard 2: Limit-up cannot buy
                    prev_c_raw = float(close_raw.iat[i - 1, col_idx])
                    cur_o_raw = float(open_raw.iat[i, col_idx])
                    lim = _daily_limit_threshold(c, dt)
                    if prev_c_raw > 0 and (cur_o_raw / prev_c_raw - 1.0) >= lim:
                        blocked_events += 1
                        continue

                    cur_o_hfq = float(open_hfq.iat[i, col_idx])
                    if cur_o_hfq <= 0 or cur_o_raw <= 0:
                        continue

                    if cfg.mode == "c_class":
                        if alloc_budget < cfg.c_class_min_order_rmb:
                            continue
                        gross_spend = min(alloc_budget, cash)
                        comm = _calc_commission(gross_spend, "buy", 0, cfg)
                        net_for_asset = max(0.0, gross_spend - comm)
                        slip_cost = net_for_asset * slip
                        eff_notional = max(0.0, net_for_asset - slip_cost)
                        units_bought = eff_notional / cur_o_hfq
                        if units_bought <= 0:
                            continue
                        cash -= gross_spend
                        hfq_units[c] += units_bought
                        last_buy_date[c] = dt
                        total_fees += comm + slip_cost
                        trades.append(
                            {
                                "date": str(dt.date()),
                                "ticker": c,
                                "side": "BUY",
                                "raw_price": round(cur_o_raw, 4),
                                "notional": round(gross_spend, 2),
                                "fee": round(comm + slip_cost, 4),
                                "hold_days": 0,
                            }
                        )
                    else:
                        # Exchange ETF: integer multiples of 100 shares
                        est_comm = 5.0 if cfg.mode == "etf_min5" else alloc_budget * 0.0001
                        avail_for_shares = min(alloc_budget, cash) - est_comm
                        if avail_for_shares <= 0:
                            continue
                        lot_cost = cur_o_raw * 100.0 * (1.0 + slip)
                        lots = int(avail_for_shares // lot_cost)
                        if lots <= 0:
                            continue
                        gross_notional = lots * 100.0 * cur_o_raw
                        slip_cost = gross_notional * slip
                        comm = _calc_commission(gross_notional, "buy", 0, cfg)
                        total_outflow = gross_notional + slip_cost + comm
                        if total_outflow > cash:
                            lots -= 1
                            if lots <= 0:
                                continue
                            gross_notional = lots * 100.0 * cur_o_raw
                            slip_cost = gross_notional * slip
                            comm = _calc_commission(gross_notional, "buy", 0, cfg)
                            total_outflow = gross_notional + slip_cost + comm
                        units_bought = gross_notional / cur_o_hfq
                        cash -= total_outflow
                        hfq_units[c] += units_bought
                        last_buy_date[c] = dt
                        total_fees += comm + slip_cost
                        trades.append(
                            {
                                "date": str(dt.date()),
                                "ticker": c,
                                "side": "BUY",
                                "raw_price": round(cur_o_raw, 4),
                                "notional": round(gross_notional, 2),
                                "fee": round(comm + slip_cost, 4),
                                "hold_days": 0,
                            }
                        )

        # 2) Mark-to-market at day i CLOSE (deduct C-class ongoing daily service fee)
        invested_val = 0.0
        for col_idx, c in enumerate(tickers):
            if hfq_units[c] > 0:
                if cfg.mode == "c_class":
                    hfq_units[c] *= 1.0 - cfg.c_class_annual_service_fee / 365.0
                invested_val += hfq_units[c] * float(close_hfq.iat[i, col_idx])

        equity = cash + invested_val
        active_holdings = [c for c in tickers if hfq_units[c] * float(close_hfq.iat[i, tickers.index(c)]) > 1.0]
        equity_rows.append(
            {
                "date": dt,
                "equity": equity,
                "cash": cash,
                "holdings": ",".join(active_holdings) if active_holdings else "CASH",
            }
        )

    eq_df = pd.DataFrame(equity_rows).set_index("date")
    eq_df["ret"] = eq_df["equity"].pct_change().fillna(0.0)
    metrics = compute_metrics(eq_df, initial_capital, trades, total_fees, blocked_events)
    return {"equity_curve": eq_df, "trades": trades, "metrics": metrics}


def compute_metrics(
    eq_df: pd.DataFrame,
    initial_capital: float,
    trades: list[dict[str, Any]],
    total_fees: float,
    blocked_events: int,
) -> dict[str, Any]:
    rets = eq_df["ret"]
    n_days = len(eq_df)
    years = max(n_days / 252.0, 1e-6)
    final_eq = float(eq_df["equity"].iloc[-1])
    total_ret = final_eq / initial_capital - 1.0
    cagr = (final_eq / initial_capital) ** (1.0 / years) - 1.0 if final_eq > 0 else -1.0

    std_d = float(rets.std(ddof=1)) if n_days > 1 else 0.0
    mean_d = float(rets.mean()) if n_days > 1 else 0.0
    ann_vol = std_d * np.sqrt(252.0)
    sharpe = (mean_d / std_d * np.sqrt(252.0)) if std_d > 1e-12 else 0.0
    t_stat = (mean_d / std_d * np.sqrt(n_days)) if std_d > 1e-12 else 0.0

    running_max = eq_df["equity"].cummax()
    drawdown = eq_df["equity"] / running_max - 1.0
    max_dd = float(drawdown.min())
    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    return {
        "start_date": str(eq_df.index[0].date()),
        "end_date": str(eq_df.index[-1].date()),
        "trading_days": n_days,
        "years": round(years, 2),
        "initial_capital": round(initial_capital, 2),
        "final_equity": round(final_eq, 2),
        "total_return_pct": round(total_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "t_stat": round(t_stat, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 2),
        "trade_count": len(trades),
        "trades_per_year": round(len(trades) / years, 1),
        "total_fees_rmb": round(total_fees, 2),
        "fees_pct_of_init": round(total_fees / initial_capital * 100.0, 2),
        "blocked_events": blocked_events,
    }


def append_trial_log(
    strategy: str,
    params: dict[str, Any],
    cost_mode: str,
    capital: float,
    train_m: dict[str, Any],
    oos_m: dict[str, Any],
    verdict: str,
    notes: str = "",
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    header = [
        "timestamp",
        "strategy",
        "params_json",
        "cost_mode",
        "capital",
        "train_period",
        "train_cagr_pct",
        "train_sharpe",
        "train_t_stat",
        "train_max_dd_pct",
        "train_trades",
        "oos_period",
        "oos_cagr_pct",
        "oos_sharpe",
        "oos_t_stat",
        "oos_max_dd_pct",
        "oos_trades",
        "oos_trades_per_yr",
        "oos_fees_pct",
        "verdict",
        "notes",
    ]
    file_exists = TRIALS_CSV.exists()
    with TRIALS_CSV.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(
            [
                datetime.now().isoformat(timespec="seconds"),
                strategy,
                json.dumps(params, ensure_ascii=False, sort_keys=True),
                cost_mode,
                capital,
                f"{train_m['start_date']}~{train_m['end_date']}",
                train_m["cagr_pct"],
                train_m["sharpe"],
                train_m["t_stat"],
                train_m["max_drawdown_pct"],
                train_m["trade_count"],
                f"{oos_m['start_date']}~{oos_m['end_date']}",
                oos_m["cagr_pct"],
                oos_m["sharpe"],
                oos_m["t_stat"],
                oos_m["max_drawdown_pct"],
                oos_m["trade_count"],
                oos_m["trades_per_year"],
                oos_m["fees_pct_of_init"],
                verdict,
                notes,
            ]
        )


def run_split_backtest(
    strategy_name: str,
    panel: dict[str, pd.DataFrame],
    universe: dict[str, Any],
    params: dict[str, Any] | None = None,
    capital: float = 100000.0,
    cost_mode: str = "c_class",
    log_trial: bool = True,
) -> dict[str, Any]:
    risk_tickers = [a["code"] for a in universe["assets"] if a["role"] == "risk"]
    defensive_ticker = universe["defensive_ticker"]
    effective_params = dict(STRATEGY_REGISTRY[strategy_name]["default_params"])
    if params:
        effective_params.update(params)

    weights = compute_target_weights(strategy_name, panel, risk_tickers, defensive_ticker, effective_params)
    n = len(panel["close_hfq"])
    cut = int(n * 0.7)
    cfg = CostConfig(mode=cost_mode)

    train_res = simulate_slice(panel, weights, 0, cut, capital, cfg)
    oos_res = simulate_slice(panel, weights, cut, n, capital, cfg)
    full_res = simulate_slice(panel, weights, 0, n, capital, cfg)

    oos_m = oos_res["metrics"]
    passed = (
        strategy_name != "hs300_buy_and_hold"
        and oos_m["sharpe"] >= 1.0
        and abs(oos_m["max_drawdown_pct"]) <= 15.0
        and oos_m["trades_per_year"] <= 35.0
        and oos_m["t_stat"] >= 2.0
    )
    verdict = "BENCHMARK" if strategy_name == "hs300_buy_and_hold" else ("CANDIDATE" if passed else "REJECT")

    if log_trial:
        append_trial_log(
            strategy=strategy_name,
            params=effective_params,
            cost_mode=cost_mode,
            capital=capital,
            train_m=train_res["metrics"],
            oos_m=oos_res["metrics"],
            verdict=verdict,
        )

    return {
        "strategy": strategy_name,
        "label": STRATEGY_REGISTRY[strategy_name]["label"],
        "params": effective_params,
        "cost_mode": cost_mode,
        "capital": capital,
        "split_date": str(panel["close_hfq"].index[cut].date()),
        "train": train_res,
        "oos": oos_res,
        "full": full_res,
        "verdict": verdict,
    }


def _svg_equity_chart(
    series_map: dict[str, pd.Series],
    split_date: str,
    width: int = 920,
    height: int = 340,
) -> str:
    colors = ["#2563eb", "#16a34a", "#ea580c", "#94a3b8", "#7c3aed"]
    pad_l, pad_r, pad_t, pad_b = 58, 20, 20, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    first_s = next(iter(series_map.values()))
    dates = first_s.index
    n = len(dates)
    all_vals = np.concatenate([s.values for s in series_map.values()])
    vmin, vmax = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
    if vmax - vmin < 1e-6:
        vmax = vmin + 0.1

    def x_pos(idx: int) -> float:
        return pad_l + (idx / max(n - 1, 1)) * plot_w

    def y_pos(val: float) -> float:
        return pad_t + plot_h - ((val - vmin) / (vmax - vmin)) * plot_h

    split_idx = int(np.searchsorted(dates, pd.Timestamp(split_date)))
    split_x = x_pos(min(split_idx, n - 1))

    grid_lines = []
    for k in range(5):
        v = vmin + (vmax - vmin) * k / 4.0
        y = y_pos(v)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="11" fill="#64748b" text-anchor="end">{v:.2f}</text>'
        )

    polylines = []
    legend_items = []
    for idx_s, (name, ser) in enumerate(series_map.items()):
        color = colors[idx_s % len(colors)]
        step = max(1, n // 450)
        pts = [f"{x_pos(i):.1f},{y_pos(float(ser.iloc[i])):.1f}" for i in range(0, n, step)]
        if (n - 1) % step != 0:
            pts.append(f"{x_pos(n - 1):.1f},{y_pos(float(ser.iloc[-1])):.1f}")
        dash = ' stroke-dasharray="5,4"' if "基准" in name else ""
        polylines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{dash} points="{" ".join(pts)}"/>'
        )
        legend_items.append(
            f'<span style="display:inline-flex;align-items:center;margin-right:16px;font-size:13px;">'
            f'<span style="width:12px;height:3px;background:{color};display:inline-block;margin-right:6px;"></span>{name}</span>'
        )

    return f"""
    <div style="margin-bottom:8px;">{"".join(legend_items)}</div>
    <svg viewBox="0 0 {width} {height}" style="width:100%;max-width:{width}px;height:auto;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">
      <rect x="{split_x:.1f}" y="{pad_t}" width="{width - pad_r - split_x:.1f}" height="{plot_h}" fill="#f0fdf4" opacity="0.65"/>
      {"".join(grid_lines)}
      <line x1="{split_x:.1f}" y1="{pad_t}" x2="{split_x:.1f}" y2="{height - pad_b}" stroke="#16a34a" stroke-dasharray="4,4" stroke-width="1.5"/>
      <text x="{split_x + 6:.1f}" y="{pad_t + 14}" font-size="11" fill="#15803d">样本外 30% OOS ({split_date} 起)</text>
      {"".join(polylines)}
      <text x="{pad_l}" y="{height - 10}" font-size="11" fill="#64748b">{dates[0].date()}</text>
      <text x="{width - pad_r}" y="{height - 10}" font-size="11" fill="#64748b" text-anchor="end">{dates[-1].date()}</text>
    </svg>
    """


def generate_html_report(
    results_100k: list[dict[str, Any]],
    cost_comparison_300: list[dict[str, Any]],
    best_result: dict[str, Any],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    series_map = {
        r["label"]: r["full"]["equity_curve"]["equity"] / r["capital"] for r in results_100k
    }
    svg_chart = _svg_equity_chart(series_map, results_100k[0]["split_date"])

    rows_main = []
    for r in results_100k:
        tm, om = r["train"]["metrics"], r["oos"]["metrics"]
        badge_color = "#16a34a" if r["verdict"] == "CANDIDATE" else ("#64748b" if r["verdict"] == "BENCHMARK" else "#dc2626")
        rows_main.append(
            f"<tr><td><b>{r['label']}</b><br><small>{r['strategy']}</small></td>"
            f"<td>{tm['cagr_pct']}%</td><td>{tm['sharpe']}</td><td>{tm['max_drawdown_pct']}%</td>"
            f"<td><b>{om['cagr_pct']}%</b></td><td><b>{om['sharpe']}</b></td><td>{om['t_stat']}</td>"
            f"<td>{om['max_drawdown_pct']}%</td><td>{om['trades_per_year']}</td>"
            f"<td><span style='color:#fff;background:{badge_color};padding:2px 8px;border-radius:12px;font-size:12px;'>{r['verdict']}</span></td></tr>"
        )

    rows_300 = []
    mode_names = {
        "c_class": "支付宝/天天基金 C 类联接（满7天0赎回费，10元起）",
        "etf_no_min5": "场内免五低佣 ETF（万1，100份整手）",
        "etf_min5": "传统场内最低5元佣金 ETF（万2.5最低5元，100份整手）",
    }
    for r in cost_comparison_300:
        om = r["oos"]["metrics"]
        rows_300.append(
            f"<tr><td>{mode_names.get(r['cost_mode'], r['cost_mode'])}</td>"
            f"<td>{om['initial_capital']} 元</td><td><b>{om['final_equity']} 元</b></td>"
            f"<td>{om['total_return_pct']}%</td><td>{om['trade_count']} 次</td>"
            f"<td><b>{om['total_fees_rmb']} 元 ({om['fees_pct_of_init']}%)</b></td></tr>"
        )

    recent_trades = best_result["oos"]["trades"][-20:]
    trade_rows = [
        f"<tr><td>{t['date']}</td><td>{t['ticker']}</td><td>{t['side']}</td>"
        f"<td>{t['raw_price']}</td><td>{t['notional']} 元</td><td>{t['fee']} 元</td><td>{t['hold_days']} 天</td></tr>"
        for t in recent_trades
    ]

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>A股 ETF 量化回测报告 (70/30 严格样本外检验)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; background:#f8fafc; color:#0f172a; max-width:1040px; margin:24px auto; padding:0 16px; }}
  h1, h2 {{ color:#0f172a; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:18px 20px; margin-bottom:20px; box-shadow:0 1px 2px rgba(0,0,0,0.03); }}
  table {{ width:100%; border-collapse:collapse; font-size:13.5px; }}
  th, td {{ border-bottom:1px solid #e2e8f0; padding:9px 8px; text-align:left; }}
  th {{ background:#f1f5f9; font-weight:600; }}
  .note {{ background:#fefce8; border-left:4px solid #eab308; padding:10px 14px; font-size:13px; border-radius:4px; }}
</style>
</head>
<body>
  <h1>A 股 ETF 低频策略回测报告（严格 70/30 切分）</h1>
  <p style="color:#475569;">生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} ｜ 成交假设：T 日收盘算信号 → T+1 日开盘价成交（含滑点、T+1、涨跌停拦截、C 类满 7 天免赎回费）</p>

  <div class="card">
    <h2>1. 策略净值曲线（全区间，浅绿底色为未动用的 30% 样本外 OOS）</h2>
    {svg_chart}
  </div>

  <div class="card">
    <h2>2. 10 万元标准模拟盘对比（C 类联接基金模式）</h2>
    <table>
      <thead>
        <tr>
          <th>策略</th><th>训练年化</th><th>训练夏普</th><th>训练最大回撤</th>
          <th>OOS 年化</th><th>OOS 夏普</th><th>OOS t统计量</th><th>OOS 最大回撤</th><th>年均交易次数</th><th>初筛结论</th>
        </tr>
      </thead>
      <tbody>{"".join(rows_main)}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>3. 300 元本金在 3 种真实交易通道下的 OOS 实测对比（以候选策略 {best_result['label']} 为例）</h2>
    <div class="note">重点看最后一列“总手续费占本金比”：这就是为什么 300 元本金严禁在“最低 5 元佣金”的普通股票账户里频繁买卖，而更适合支付宝/天天基金 C 类联接基金。</div>
    <br/>
    <table>
      <thead>
        <tr><th>交易通道与费率模式</th><th>初始本金</th><th>样本外期末资金</th><th>样本外总收益</th><th>交易笔数</th><th>总手续费（占初始本金）</th></tr>
      </thead>
      <tbody>{"".join(rows_300)}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>4. 候选策略最近 20 笔样本外成交明细（人工肉眼复核用）</h2>
    <table>
      <thead>
        <tr><th>成交日期</th><th>ETF代码</th><th>方向</th><th>开盘成交价</th><th>成交金额</th><th>手续费+滑点</th><th>持有自然日</th></tr>
      </thead>
      <tbody>{"".join(trade_rows)}</tbody>
    </table>
  </div>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run strict 70/30 A-share ETF backtests.")
    parser.add_argument("--no-log", action="store_true", help="Do not append to reports/trials.csv")
    args = parser.parse_args()

    universe = load_universe()
    panel = load_panel(common_window_only=True)

    print("=== Running 100,000 RMB Standard Simulation (C-Class Cost Mode, 70/30 Split) ===")
    results_100k = []
    for name in STRATEGY_REGISTRY:
        res = run_split_backtest(
            strategy_name=name,
            panel=panel,
            universe=universe,
            capital=100000.0,
            cost_mode="c_class",
            log_trial=not args.no_log,
        )
        results_100k.append(res)
        tm, om = res["train"]["metrics"], res["oos"]["metrics"]
        print(
            f"[{res['verdict']:9s}] {name:22s} | "
            f"TRAIN(70%) CAGR={tm['cagr_pct']:6.2f}% Sharpe={tm['sharpe']:4.2f} DD={tm['max_drawdown_pct']:6.2f}% | "
            f"OOS(30%) CAGR={om['cagr_pct']:6.2f}% Sharpe={om['sharpe']:4.2f} t={om['t_stat']:4.2f} "
            f"DD={om['max_drawdown_pct']:6.2f}% trades/yr={om['trades_per_year']:4.1f}"
        )

    # Pick top active strategy by TRAIN Sharpe ONLY (never select by OOS!)
    active_results = [r for r in results_100k if r["strategy"] != "hs300_buy_and_hold"]
    best_by_train = max(active_results, key=lambda r: r["train"]["metrics"]["sharpe"])
    print(f"\nSelected candidate strictly by TRAIN(70%) Sharpe: {best_by_train['strategy']}")

    print("\n=== Running 300 RMB Cost-Channel Stress Test on Candidate ===")
    cost_comp = []
    for mode in ("c_class", "etf_no_min5", "etf_min5"):
        res_300 = run_split_backtest(
            strategy_name=best_by_train["strategy"],
            panel=panel,
            universe=universe,
            capital=300.0,
            cost_mode=mode,
            log_trial=not args.no_log,
        )
        cost_comp.append(res_300)
        om = res_300["oos"]["metrics"]
        print(
            f"  mode={mode:12s} | OOS final={om['final_equity']:6.2f} RMB ({om['total_return_pct']:+6.2f}%) "
            f"| trades={om['trade_count']:3d} | total_fees={om['total_fees_rmb']:6.2f} RMB ({om['fees_pct_of_init']:.2f}% of 300)"
        )

    html_out = REPORTS_DIR / "backtest_report.html"
    generate_html_report(results_100k, cost_comp, best_by_train, html_out)
    print(f"\nHTML report saved to: {html_out}")
    print(f"Trials log saved to : {TRIALS_CSV}")


if __name__ == "__main__":
    main()
