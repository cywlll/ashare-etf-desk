"""Unit tests for the immutable pre-trade risk firewall (risk/gate.py)."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from risk.gate import RiskLimits, evaluate_pre_trade


def test_min_hold_blocks_early_sell() -> None:
    dec = evaluate_pre_trade(
        desired_weights={"510300": 0.0, "511010": 1.0},
        current_weights={"510300": 1.0, "511010": 0.0},
        hold_start_dates={"510300": "2026-12-08", "511010": None},
        defensive_ticker="511010",
        today_date=date(2026, 12, 11),
        latest_data_date=date(2026, 12, 11),
        daily_return_pct=0.0,
        current_drawdown_pct=0.0,
        today_ticker_returns={"510300": 0.0, "511010": 0.0},
        trade_mode="c_class",
    )
    assert dec.status == "ADJUSTED_MIN_HOLD"
    assert dec.adjusted_weights["510300"] == 1.0, f"Expected locked hold, got {dec.adjusted_weights}"


def test_circuit_breaker_on_max_drawdown() -> None:
    dec = evaluate_pre_trade(
        desired_weights={"510300": 1.0, "511010": 0.0},
        current_weights={"510300": 1.0, "511010": 0.0},
        hold_start_dates={"510300": "2026-10-01", "511010": None},
        defensive_ticker="511010",
        today_date=date(2026, 12, 11),
        latest_data_date=date(2026, 12, 11),
        daily_return_pct=-0.01,
        current_drawdown_pct=-0.16,
        today_ticker_returns={"510300": -0.01, "511010": 0.0},
        limits=RiskLimits(max_drawdown_halt_pct=0.15),
    )
    assert dec.status == "CIRCUIT_BREAKER_HALT"
    assert dec.adjusted_weights["511010"] == 1.0


def test_daily_loss_freezes_new_risk() -> None:
    dec = evaluate_pre_trade(
        desired_weights={"510300": 1.0, "511010": 0.0},
        current_weights={"510300": 0.0, "511010": 1.0},
        hold_start_dates={"510300": None, "511010": "2026-10-01"},
        defensive_ticker="511010",
        today_date=date(2026, 12, 11),
        latest_data_date=date(2026, 12, 11),
        daily_return_pct=-0.025,
        current_drawdown_pct=-0.03,
        today_ticker_returns={"510300": -0.025, "511010": 0.0},
    )
    assert dec.status == "DAILY_LOSS_GUARD"
    assert dec.adjusted_weights["510300"] == 0.0
    assert dec.adjusted_weights["511010"] == 1.0


def test_stale_data_blocks_trading() -> None:
    dec = evaluate_pre_trade(
        desired_weights={"510300": 1.0, "511010": 0.0},
        current_weights={"510300": 0.0, "511010": 1.0},
        hold_start_dates={"510300": None, "511010": "2026-10-01"},
        defensive_ticker="511010",
        today_date=date(2026, 12, 25),
        latest_data_date=date(2026, 12, 1),
        daily_return_pct=0.0,
        current_drawdown_pct=0.0,
        today_ticker_returns={"510300": 0.0, "511010": 0.0},
    )
    assert dec.approved is False
    assert dec.status == "DATA_STALE"


if __name__ == "__main__":
    test_min_hold_blocks_early_sell()
    test_circuit_breaker_on_max_drawdown()
    test_daily_loss_freezes_new_risk()
    test_stale_data_blocks_trading()
    print("ALL 4 RISK GATE UNIT TESTS PASSED!")
