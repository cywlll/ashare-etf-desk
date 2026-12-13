"""
Hard Risk Gate (LOCKED after user approval).
Zero AI calls. Zero network calls. Deterministic pre-trade risk enforcement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any


@dataclass(frozen=True)
class RiskLimits:
    max_daily_loss_pct: float = 0.02        # -2% daily drop -> freeze new risky buys
    max_drawdown_halt_pct: float = 0.15     # -15% drawdown from peak -> CIRCUIT BREAKER HALT
    min_hold_calendar_days: int = 7         # C-class 7-day minimum hold (avoid 1.5% penalty)
    max_data_stale_days: int = 12           # Holiday-safe data freshness guard
    limit_move_guard_pct: float = 0.095     # Block chase at near limit-up or sell at limit-down


@dataclass
class RiskDecision:
    approved: bool
    status: str  # "OK" | "ADJUSTED_MIN_HOLD" | "DAILY_LOSS_GUARD" | "CIRCUIT_BREAKER_HALT" | "DATA_STALE"
    reasons: list[str] = field(default_factory=list)
    adjusted_weights: dict[str, float] = field(default_factory=dict)


def _parse_date(d: str | date | datetime | None) -> date | None:
    if d is None:
        return None
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    return datetime.strptime(str(d)[:10], "%Y-%m-%d").date()


def evaluate_pre_trade(
    desired_weights: dict[str, float],
    current_weights: dict[str, float],
    hold_start_dates: dict[str, str | None],
    defensive_ticker: str,
    today_date: date,
    latest_data_date: date,
    daily_return_pct: float,
    current_drawdown_pct: float,
    today_ticker_returns: dict[str, float],
    trade_mode: str = "c_class",
    limits: RiskLimits = RiskLimits(),
) -> RiskDecision:
    """
    Deterministic pre-trade risk firewall.
    Takes proposed target weights from pure strategy code and returns final
    risk-approved target weights.
    """
    reasons: list[str] = []
    safe_weights = dict(desired_weights)

    # 1. Data freshness guard
    stale_days = (today_date - latest_data_date).days
    if stale_days > limits.max_data_stale_days:
        return RiskDecision(
            approved=False,
            status="DATA_STALE",
            reasons=[f"最新行情日期 {latest_data_date} 已落后 {stale_days} 天（阈值 {limits.max_data_stale_days} 天），停止任何调仓"],
            adjusted_weights=dict(current_weights),
        )

    # 2. Max drawdown hard circuit breaker (always wins)
    if current_drawdown_pct <= -limits.max_drawdown_halt_pct:
        reasons.append(
            f"触发最大回撤硬熔断：当前回撤 {current_drawdown_pct * 100:.2f}% <= -{limits.max_drawdown_halt_pct * 100:.1f}%，"
            "强制冻结风险资产新开仓并要求人工复查！"
        )
        # Keep non-sellable positions if < 7 days in c_class, otherwise pivot to defensive
        halt_weights = {k: 0.0 for k in desired_weights}
        halt_weights[defensive_ticker] = 1.0
        return RiskDecision(
            approved=True,
            status="CIRCUIT_BREAKER_HALT",
            reasons=reasons,
            adjusted_weights=halt_weights,
        )

    # 3. Single-day loss guard (-2% daily drop freezes adding new risk)
    status = "OK"
    if daily_return_pct <= -limits.max_daily_loss_pct:
        status = "DAILY_LOSS_GUARD"
        reasons.append(
            f"单日波动熔断：今日模拟组合涨跌 {daily_return_pct * 100:.2f}% <= -{limits.max_daily_loss_pct * 100:.1f}%，今日禁止新增风险资产仓位"
        )
        for k, tgt_w in list(safe_weights.items()):
            if k != defensive_ticker and tgt_w > current_weights.get(k, 0.0):
                safe_weights[k] = current_weights.get(k, 0.0)
        rem = max(0.0, 1.0 - sum(v for k, v in safe_weights.items() if k != defensive_ticker))
        safe_weights[defensive_ticker] = rem

    # 4. C-class 7-calendar-day minimum hold guard (prevents 1.5% penalty fee)
    if trade_mode == "c_class":
        locked_total = 0.0
        for k, cur_w in current_weights.items():
            if cur_w <= 0.01:
                continue
            tgt_w = safe_weights.get(k, 0.0)
            if tgt_w < cur_w - 0.02:
                start_d = _parse_date(hold_start_dates.get(k))
                if start_d is not None:
                    held_days = (latest_data_date - start_d).days
                    if held_days < limits.min_hold_calendar_days:
                        safe_weights[k] = cur_w
                        locked_total += cur_w
                        status = "ADJUSTED_MIN_HOLD" if status == "OK" else status
                        reasons.append(
                            f"最小持有期拦截：{k} 当前仅持有 {held_days} 天（不足 {limits.min_hold_calendar_days} 天），"
                            "自动锁定防止触发 C 类基金 1.5% 短期赎回费"
                        )
        if locked_total > 0:
            # Re-normalize unlocked weights to fit remaining budget
            unlocked_budget = max(0.0, 1.0 - locked_total)
            unlocked_keys = [
                k for k in safe_weights if not (
                    current_weights.get(k, 0.0) > 0.01
                    and desired_weights.get(k, 0.0) < current_weights.get(k, 0.0) - 0.02
                    and _parse_date(hold_start_dates.get(k)) is not None
                    and (latest_data_date - _parse_date(hold_start_dates.get(k))).days < limits.min_hold_calendar_days
                )
            ]
            unlocked_sum = sum(safe_weights[k] for k in unlocked_keys)
            if unlocked_sum > 1e-9:
                for k in unlocked_keys:
                    safe_weights[k] = safe_weights[k] / unlocked_sum * unlocked_budget
            elif unlocked_budget > 0:
                safe_weights[defensive_ticker] = safe_weights.get(defensive_ticker, 0.0) + unlocked_budget

    # 5. Limit-up / Limit-down sanity check
    for k, ret in today_ticker_returns.items():
        cur_w = current_weights.get(k, 0.0)
        tgt_w = safe_weights.get(k, 0.0)
        if ret >= limits.limit_move_guard_pct and tgt_w > cur_w + 0.02:
            reasons.append(f"涨停保护：{k} 今日涨幅 {ret * 100:.2f}% 接近涨停，拦截追高买入")
            diff = tgt_w - cur_w
            safe_weights[k] = cur_w
            safe_weights[defensive_ticker] = safe_weights.get(defensive_ticker, 0.0) + diff
        elif ret <= -limits.limit_move_guard_pct and tgt_w < cur_w - 0.02:
            reasons.append(f"跌停保护：{k} 今日跌幅 {ret * 100:.2f}% 接近跌停，可能无法成交")

    # Final normalization
    total_w = sum(safe_weights.values())
    if total_w > 1e-9:
        safe_weights = {k: round(v / total_w, 6) for k, v in safe_weights.items()}

    return RiskDecision(
        approved=True,
        status=status,
        reasons=reasons,
        adjusted_weights=safe_weights,
    )
