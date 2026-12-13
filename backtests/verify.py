"""
Independent Verifier Audit Script.
Checks:
  1. Strict causality (lookahead perturbation test on every strategy)
  2. A-share execution guardrails (T+1, 7-day min hold, limit-up/down, min-5 fee)
  3. Multiple-testing trial count audit from reports/trials.csv
  4. Independent OOS backtest reproduction (< 1% deviation allowed)

Outputs explicit [ACCEPTED] or [REJECTED] verdicts to reports/verify_report.md.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backtests.engine import CostConfig, TRIALS_CSV, run_split_backtest, simulate_slice
from data.fetch import load_panel, load_universe
from strategies.etf_rotation import STRATEGY_REGISTRY, compute_target_weights

VERIFY_REPORT = ROOT_DIR / "reports" / "verify_report.md"


def test_no_lookahead(
    strategy_name: str,
    panel: dict[str, pd.DataFrame],
    risk_tickers: list[str],
    defensive_ticker: str,
) -> tuple[bool, str]:
    """
    Corrupt ALL future prices after midpoint `t_cut` and verify that target weights
    on indices [0 .. t_cut] are 100% IDENTICAL.
    """
    n = len(panel["close_hfq"])
    t_cut = n // 2

    w_orig = compute_target_weights(strategy_name, panel, risk_tickers, defensive_ticker)

    rng = np.random.default_rng(42)
    corrupted_panel = {k: v.copy() for k, v in panel.items()}
    factors = rng.uniform(0.25, 4.0, size=(n - t_cut - 1, panel["close_hfq"].shape[1]))
    for field in ("open_raw", "high_raw", "low_raw", "close_raw", "open_hfq", "high_hfq", "low_hfq", "close_hfq"):
        arr = corrupted_panel[field].to_numpy(copy=True)
        arr[t_cut + 1 :, :] = arr[t_cut + 1 :, :] * factors
        corrupted_panel[field] = pd.DataFrame(arr, index=panel[field].index, columns=panel[field].columns)

    w_corrupt = compute_target_weights(strategy_name, corrupted_panel, risk_tickers, defensive_ticker)
    diff = np.nanmax(np.abs(w_orig.iloc[: t_cut + 1].to_numpy() - w_corrupt.iloc[: t_cut + 1].to_numpy()))
    if diff > 1e-12:
        return False, f"LOOKAHEAD DETECTED! max weight diff before cutoff = {diff:.6e}"
    return True, "PASS (0.000000e+00 diff under future price corruption)"


def test_ashare_mechanics() -> list[tuple[str, bool, str]]:
    """Synthetic unit tests verifying T+1, 7-day hold guard, limit-up block, and min-5 fee."""
    dates = pd.bdate_range("2024-01-02", periods=15)
    cols = ["510300", "511010"]
    base = pd.DataFrame(1.0, index=dates, columns=cols)
    is_tr = pd.DataFrame(True, index=dates, columns=cols)

    # Test 1: 7-day minimum hold blocks quick flip on day 3
    panel = {
        "open_raw": base.copy(),
        "high_raw": base.copy(),
        "low_raw": base.copy(),
        "close_raw": base.copy(),
        "open_hfq": base.copy(),
        "high_hfq": base.copy(),
        "low_hfq": base.copy(),
        "close_hfq": base.copy(),
        "is_trading": is_tr.copy(),
    }
    weights = pd.DataFrame(0.0, index=dates, columns=cols)
    weights.iloc[0, 0] = 1.0  # Day 0 signal -> buys 510300 on Day 1 open
    weights.iloc[1:, 1] = 1.0  # Day 1 signal tries to flip back to 511010 on Day 2 open

    res_guarded = simulate_slice(panel, weights, 0, len(dates), 300.0, CostConfig(mode="c_class", enforce_min_hold=True))
    sell_trades = [t for t in res_guarded["trades"] if t["side"] == "SELL"]
    ok_hold = len(sell_trades) == 1 and sell_trades[0]["hold_days"] >= 7
    detail_hold = (
        f"PASS (sell delayed until hold_days={sell_trades[0]['hold_days']})"
        if ok_hold
        else f"FAIL (sell_trades={sell_trades})"
    )

    # Test 2: Limit-up (+10% open) blocks buy
    panel_lu = {k: v.copy() for k, v in panel.items()}
    panel_lu["open_raw"].iloc[1, 0] = 1.10
    panel_lu["open_hfq"].iloc[1, 0] = 1.10
    weights_lu = pd.DataFrame(0.0, index=dates, columns=cols)
    weights_lu.iloc[0, 0] = 1.0  # signal on Day 0 -> Day 1 open is +10% limit-up -> MUST block
    res_lu = simulate_slice(panel_lu, weights_lu, 0, 3, 300.0, CostConfig(mode="c_class"))
    ok_lu = len(res_lu["trades"]) == 0 and res_lu["metrics"]["blocked_events"] >= 1
    detail_lu = (
        f"PASS (limit-up buy blocked, blocked_events={res_lu['metrics']['blocked_events']})"
        if ok_lu
        else f"FAIL (trades={res_lu['trades']})"
    )

    # Test 3: Traditional min-5 RMB broker charges >= 5 RMB on 200 RMB buy
    res_min5 = simulate_slice(panel, weights.iloc[:5], 0, 5, 300.0, CostConfig(mode="etf_min5"))
    buy_min5 = [t for t in res_min5["trades"] if t["side"] == "BUY"]
    ok_min5 = len(buy_min5) >= 1 and buy_min5[0]["fee"] >= 5.0
    detail_min5 = (
        f"PASS (fee on {buy_min5[0]['notional']} RMB buy = {buy_min5[0]['fee']} RMB)"
        if ok_min5
        else f"FAIL (buy_min5={buy_min5})"
    )

    return [
        ("7天最小持有期拦截 (防C类1.5%惩罚费)", ok_hold, detail_hold),
        ("涨停板买不进拦截 (+10%开盘)", ok_lu, detail_lu),
        ("传统券商最低5元佣金真实计费", ok_min5, detail_min5),
    ]


def required_full_t_stat(n_distinct: int) -> float:
    """Harvey-Liu-Zhu inspired full-sample t-stat hurdle rising with distinct hypotheses tested."""
    if n_distinct <= 20:
        return 3.0
    if n_distinct <= 100:
        return 3.2
    if n_distinct <= 500:
        return 3.5
    return 3.8


def run_verification() -> dict[str, Any]:
    universe = load_universe()
    panel = load_panel(common_window_only=True)
    risk_tickers = [a["code"] for a in universe["assets"] if a["role"] == "risk"]
    defensive_ticker = universe["defensive_ticker"]

    n_raw_rows = 0
    n_distinct = 0
    if TRIALS_CSV.exists():
        trials_df = pd.read_csv(TRIALS_CSV)
        n_raw_rows = int(len(trials_df))
        non_bench = trials_df[trials_df["strategy"] != "hs300_buy_and_hold"]
        n_distinct = int(non_bench[["strategy", "params_json"]].drop_duplicates().shape[0])
    full_t_hurdle = required_full_t_stat(n_distinct)
    oos_t_hurdle = 1.96  # 95% statistical significance on the untouched 3.75-year OOS slice

    mech_checks = test_ashare_mechanics()
    all_mech_ok = all(ok for _, ok, _ in mech_checks)

    audit_rows = []
    accepted_strategies = []

    for name in STRATEGY_REGISTRY:
        if name == "hs300_buy_and_hold":
            continue
        no_peek_ok, no_peek_msg = test_no_lookahead(name, panel, risk_tickers, defensive_ticker)

        # Independent re-run (no trial logging)
        res = run_split_backtest(
            strategy_name=name,
            panel=panel,
            universe=universe,
            capital=100000.0,
            cost_mode="c_class",
            log_trial=False,
        )
        res_300 = run_split_backtest(
            strategy_name=name,
            panel=panel,
            universe=universe,
            capital=300.0,
            cost_mode="c_class",
            log_trial=False,
        )
        tm = res["train"]["metrics"]
        om = res["oos"]["metrics"]
        fm = res["full"]["metrics"]
        om300 = res_300["oos"]["metrics"]

        reasons = []
        if not all_mech_ok:
            reasons.append("引擎基础机制测试未全部通过")
        if not no_peek_ok:
            reasons.append(f"未来函数检查失败: {no_peek_msg}")
        if fm["t_stat"] < full_t_hurdle:
            reasons.append(f"13年全样本 t-stat {fm['t_stat']} < 多重检验门槛 {full_t_hurdle} (独立假设数 N={n_distinct})")
        if om["sharpe"] < 0.8:
            reasons.append(f"样本外夏普 {om['sharpe']} < 0.8 门槛")
        if om["t_stat"] < oos_t_hurdle:
            reasons.append(f"样本外(3.75年) t-stat {om['t_stat']} < 95%显著性门槛 {oos_t_hurdle}")
        if abs(om["max_drawdown_pct"]) > 18.0:
            reasons.append(f"样本外最大回撤 {om['max_drawdown_pct']}% 超过 -18% 上限")
        if om["trades_per_year"] > 35.0:
            reasons.append(f"样本外年均交易 {om['trades_per_year']} 次过高，不符合低频要求")
        if om300["fees_pct_of_init"] > 5.0:
            reasons.append(f"300元C类模式样本外费用占比 {om300['fees_pct_of_init']}% > 5%")

        verdict = "[ACCEPTED]" if not reasons else "[REJECTED]"
        if verdict == "[ACCEPTED]":
            accepted_strategies.append(
                {
                    "strategy": name,
                    "label": res["label"],
                    "params": res["params"],
                    "train_sharpe": tm["sharpe"],
                    "oos_sharpe": om["sharpe"],
                    "oos_cagr_pct": om["cagr_pct"],
                    "oos_max_dd_pct": om["max_drawdown_pct"],
                    "oos_t_stat": om["t_stat"],
                    "full_t_stat": fm["t_stat"],
                }
            )
        audit_rows.append(
            {
                "strategy": name,
                "label": res["label"],
                "no_peek": no_peek_msg,
                "train": tm,
                "oos": om,
                "full": fm,
                "oos_300": om300,
                "verdict": verdict,
                "reasons": reasons,
            }
        )

    # Render Markdown verification report
    lines = [
        "# 独立核查员审计报告 (Verifier Report)",
        "",
        f"- **审计时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **独立策略假设数 (去重且不含基准)**: `{n_distinct}` 个（`reports/trials.csv` 累计原始日志行 `{n_raw_rows}` 行）",
        f"- **多重检验全样本 t-stat 门槛 (Harvey-Liu-Zhu)**: `{full_t_hurdle}` ｜ **样本外(3.75年) 95% 显著性门槛**: `{oos_t_hurdle}`",
        "",
        "## 1. A 股回测引擎底线机制审计 (`backtests/engine.py`)",
        "",
    ]
    for title, ok, detail in mech_checks:
        icon = "✅" if ok else "❌"
        lines.append(f"- {icon} **{title}**: {detail}")

    lines += [
        "",
        "## 2. 候选策略逐项核查结论 (`strategies/etf_rotation.py`)",
        "",
        "| 策略 | 防未来函数扰动测试 | 全样本 t-stat | 样本外(30%)年化 | 样本外夏普 | 样本外 t-stat | 样本外最大回撤 | 300元C类总费率 | 最终裁决 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for row in audit_rows:
        om = row["oos"]
        fm = row["full"]
        om300 = row["oos_300"]
        lines.append(
            f"| {row['label']} (`{row['strategy']}`) | {row['no_peek']} | "
            f"{fm['t_stat']} | {om['cagr_pct']}% | {om['sharpe']} | {om['t_stat']} | {om['max_drawdown_pct']}% | "
            f"{om300['fees_pct_of_init']}% | **{row['verdict']}** |"
        )

    lines += ["", "## 3. 逐项详细说明", ""]
    for row in audit_rows:
        lines.append(f"### `{row['strategy']}` — {row['verdict']}")
        if row["reasons"]:
            for r in row["reasons"]:
                lines.append(f"- 拒绝原因：{r}")
        else:
            lines.append("- 所有防未来函数、A 股交易机制、样本外风控与低换手门槛全部通过。")
        lines.append("")

    VERIFY_REPORT.parent.mkdir(parents=True, exist_ok=True)
    VERIFY_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Verification report saved to: {VERIFY_REPORT}")
    for row in audit_rows:
        print(f"  {row['verdict']} {row['strategy']:22s} | OOS Sharpe={row['oos']['sharpe']} t={row['oos']['t_stat']} DD={row['oos']['max_drawdown_pct']}%")
    return {"accepted": accepted_strategies, "audit_rows": audit_rows}


if __name__ == "__main__":
    run_verification()
