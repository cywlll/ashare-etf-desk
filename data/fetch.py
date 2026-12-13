"""
A-share ETF historical & intraday data pipeline.
Sources (auto-fallback, fast & GitHub Actions friendly):
  1. Baostock (raw + hfq backward-adjusted OHLCV, immune to HTTP proxy issues)
  2. Tencent K-line API (raw + hfq, fast HTTPS fallback for GitHub Actions)
  3. AkShare Eastmoney (raw + hfq)
  4. AkShare Sina (raw fallback)

Saves per-ticker Parquet files to data/processed/<code>.parquet and writes an
explicit data quality report to data/data_report.json (missing bars logged,
never silently ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
UNIVERSE_PATH = ROOT_DIR / "data" / "universe.json"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
REPORT_PATH = ROOT_DIR / "data" / "data_report.json"


def _log(msg: str) -> None:
    print(msg, flush=True)


def load_universe() -> dict[str, Any]:
    with UNIVERSE_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _fetch_baostock(exchange: str, code: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    try:
        import baostock as bs

        bs_code = f"{exchange}.{code}"
        s_fmt = f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:8]}"
        e_fmt = f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:8]}"
        fields = "date,open,high,low,close,volume,amount"

        def _query(adjustflag: str) -> pd.DataFrame:
            rs = bs.query_history_k_data_plus(
                bs_code, fields, start_date=s_fmt, end_date=e_fmt, frequency="d", adjustflag=adjustflag
            )
            if rs.error_code != "0":
                return pd.DataFrame()
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            if not rows:
                return pd.DataFrame()
            return pd.DataFrame(rows, columns=rs.fields)

        raw_df = _query("3")
        hfq_df = _query("1")
        if raw_df.empty or hfq_df.empty:
            return None

        for df in (raw_df, hfq_df):
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            for col in ["open", "high", "low", "close", "volume", "amount"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        raw_df = raw_df.rename(
            columns={"open": "open_raw", "high": "high_raw", "low": "low_raw", "close": "close_raw"}
        )
        hfq_df = hfq_df.rename(
            columns={"open": "open_hfq", "high": "high_hfq", "low": "low_hfq", "close": "close_hfq"}
        )[["date", "open_hfq", "high_hfq", "low_hfq", "close_hfq"]]

        merged = pd.merge(raw_df, hfq_df, on="date", how="inner")
        return merged.dropna(subset=["close_raw", "close_hfq"]).sort_values("date").reset_index(drop=True)
    except Exception as exc:
        _log(f"  [warn] Baostock failed for {exchange}.{code}: {exc}")
        return None


def _fetch_tencent_kline_chunk(sym: str, start_fmt: str, end_fmt: str, adj: str) -> list[list[Any]]:
    url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    param = f"{sym},day,{start_fmt},{end_fmt},640,{adj}"
    resp = requests.get(url, params={"param": param}, timeout=12)
    resp.raise_for_status()
    payload = resp.json()
    node = payload.get("data", {}).get(sym, {})
    for key in (f"{adj}day", "day", "qfqday", "hfqday"):
        if key in node and isinstance(node[key], list):
            return node[key]
    return []


def _fetch_tencent_kline(exchange: str, code: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    try:
        sym = f"{exchange}{code}"
        s_year = int(start_date[:4])
        e_year = int(end_date[:4])
        raw_rows: list[list[Any]] = []
        hfq_rows: list[list[Any]] = []

        # Query in 2-year windows (each <= ~500 bars, safely under Tencent's 640-bar limit)
        y = s_year
        while y <= e_year:
            y_end = min(y + 1, e_year)
            s_fmt = f"{y}-01-01"
            e_fmt = f"{y_end}-12-31"
            raw_rows.extend(_fetch_tencent_kline_chunk(sym, s_fmt, e_fmt, ""))
            hfq_rows.extend(_fetch_tencent_kline_chunk(sym, s_fmt, e_fmt, "hfq"))
            y += 2

        if not raw_rows or not hfq_rows:
            return None

        def _parse(rows: list[list[Any]], suffix: str) -> pd.DataFrame:
            clean = [r[:6] for r in rows if len(r) >= 6]
            df = pd.DataFrame(
                clean,
                columns=["date", f"open_{suffix}", f"close_{suffix}", f"high_{suffix}", f"low_{suffix}", "volume"],
            )
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            for col in df.columns:
                if col != "date":
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            return df.drop_duplicates(subset=["date"]).sort_values("date")

        raw_df = _parse(raw_rows, "raw")
        raw_df["amount"] = raw_df["close_raw"] * raw_df["volume"] * 100.0
        hfq_df = _parse(hfq_rows, "hfq")[["date", "open_hfq", "high_hfq", "low_hfq", "close_hfq"]]
        merged = pd.merge(raw_df, hfq_df, on="date", how="inner")
        merged = merged[merged["date"] >= pd.to_datetime(start_date)]
        return merged.dropna(subset=["close_raw", "close_hfq"]).sort_values("date").reset_index(drop=True)
    except Exception as exc:
        _log(f"  [warn] Tencent K-line failed for {exchange}{code}: {exc}")
        return None


def _normalize_em_df(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    col_map = {
        "日期": "date",
        "开盘": f"open_{suffix}",
        "最高": f"high_{suffix}",
        "最低": f"low_{suffix}",
        "收盘": f"close_{suffix}",
        "成交量": "volume",
        "成交额": "amount",
    }
    keep = [c for c in col_map if c in df.columns]
    out = df[keep].rename(columns=col_map).copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    for col in out.columns:
        if col != "date":
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)


def _fetch_akshare_em(code: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    try:
        import akshare as ak

        raw_df = ak.fund_etf_hist_em(
            symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust=""
        )
        hfq_df = ak.fund_etf_hist_em(
            symbol=code, period="daily", start_date=start_date, end_date=end_date, adjust="hfq"
        )
        if raw_df is None or raw_df.empty or hfq_df is None or hfq_df.empty:
            return None

        raw_n = _normalize_em_df(raw_df, "raw")
        hfq_n = _normalize_em_df(hfq_df, "hfq")
        hfq_cols = ["date", "open_hfq", "high_hfq", "low_hfq", "close_hfq"]
        merged = pd.merge(raw_n, hfq_n[hfq_cols], on="date", how="inner")
        return merged.sort_values("date").reset_index(drop=True)
    except Exception as exc:
        _log(f"  [warn] AkShare EM failed for {code}: {exc}")
        return None


def fetch_tencent_intraday_quote(exchange: str, code: str) -> dict[str, Any] | None:
    """Fetch live intraday quote from Tencent (works reliably before 15:00 close)."""
    try:
        sym = f"{exchange}{code}"
        url = f"https://qt.gtimg.cn/q={sym}"
        resp = requests.get(url, timeout=8)
        resp.encoding = "gbk"
        text = resp.text.strip()
        if "~" not in text:
            return None
        parts = text.split('"')[1].split("~")
        if len(parts) < 38:
            return None
        price = float(parts[3])
        prev_close = float(parts[4])
        open_px = float(parts[5])
        vol = float(parts[6])
        ts_str = parts[30]
        high_px = float(parts[33])
        low_px = float(parts[34])
        amount = float(parts[37]) * 10000.0 if parts[37] else price * vol * 100.0
        if price <= 0 or open_px <= 0 or len(ts_str) < 8:
            return None
        quote_date = pd.to_datetime(ts_str[:8]).normalize()
        return {
            "date": quote_date,
            "open_raw": open_px,
            "high_raw": high_px,
            "low_raw": low_px,
            "close_raw": price,
            "prev_close_raw": prev_close,
            "volume": vol,
            "amount": amount,
            "timestamp": ts_str,
        }
    except Exception as exc:
        _log(f"  [warn] Intraday quote failed for {exchange}{code}: {exc}")
        return None


def append_intraday_bar(df: pd.DataFrame, quote: dict[str, Any]) -> tuple[pd.DataFrame, bool]:
    """Append or update today's bar using last known hfq adjustment factor."""
    if df.empty or quote is None:
        return df, False
    q_date = quote["date"]
    last_row = df.iloc[-1]
    adj_factor = float(last_row["close_hfq"] / last_row["close_raw"]) if last_row["close_raw"] > 0 else 1.0

    new_row = {
        "date": q_date,
        "open_raw": quote["open_raw"],
        "high_raw": quote["high_raw"],
        "low_raw": quote["low_raw"],
        "close_raw": quote["close_raw"],
        "volume": quote["volume"],
        "amount": quote["amount"],
        "open_hfq": quote["open_raw"] * adj_factor,
        "high_hfq": quote["high_raw"] * adj_factor,
        "low_hfq": quote["low_raw"] * adj_factor,
        "close_hfq": quote["close_raw"] * adj_factor,
    }
    if q_date in set(df["date"]):
        idx = df.index[df["date"] == q_date][0]
        for k, v in new_row.items():
            df.at[idx, k] = v
        return df, True
    if q_date > last_row["date"]:
        out = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        return out.sort_values("date").reset_index(drop=True), True
    return df, False


def fetch_all(start_date: str = "20140101", include_intraday: bool = False, source: str = "auto") -> dict[str, Any]:
    import socket

    socket.setdefaulttimeout(10)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    universe = load_universe()
    today_str = datetime.now().strftime("%Y%m%d")

    bs_logged_in = False
    bs_module = None
    bs_tried = False

    dfs: dict[str, pd.DataFrame] = {}
    sources_used: dict[str, str] = {}
    intraday_updated: dict[str, bool] = {}

    for asset in universe["assets"]:
        code = asset["code"]
        exchange = asset["exchange"]
        name = asset["name"]
        _log(f"Fetching {code} ({name}) from {start_date} to {today_str} [source={source}]...")

        df: pd.DataFrame | None = None
        used = ""

        # 1. Tencent K-line first (fast HTTPS raw+hfq, works both locally and on GitHub Actions)
        if source in ("auto", "tencent"):
            df = _fetch_tencent_kline(exchange, code, start_date, today_str)
            used = "tencent_kline"

        # 2. AkShare Eastmoney fallback
        if (df is None or df.empty) and source in ("auto", "em"):
            df = _fetch_akshare_em(code, start_date, today_str)
            used = "akshare_em"

        # 3. Baostock fallback (lazy login with 10s socket timeout)
        if (df is None or df.empty) and source in ("auto", "baostock"):
            if not bs_tried:
                bs_tried = True
                try:
                    import baostock as bs

                    bs_module = bs
                    _log("  [info] Trying Baostock login...")
                    lg = bs.login()
                    bs_logged_in = lg.error_code == "0"
                except Exception as exc:
                    _log(f"  [warn] Baostock login failed: {exc}")
            if bs_logged_in:
                df = _fetch_baostock(exchange, code, start_date, today_str)
                used = "baostock"

        if df is None or df.empty:
            existing_path = PROCESSED_DIR / f"{code}.parquet"
            if existing_path.exists():
                _log(f"  [warn] All live sources failed for {code}; using cached parquet.")
                df = pd.read_parquet(existing_path)
                used = "local_cache"
            else:
                raise RuntimeError(f"Failed to fetch data for {code} ({name}) from all sources.")

        did_intraday = False
        if include_intraday:
            quote = fetch_tencent_intraday_quote(exchange, code)
            if quote is not None:
                df, did_intraday = append_intraday_bar(df, quote)

        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        out_path = PROCESSED_DIR / f"{code}.parquet"
        # Preserve older local historical bars when doing fast incremental fetches (e.g. 400-day daily runs)
        if out_path.exists() and used != "local_cache":
            try:
                old_df = pd.read_parquet(out_path)
                old_df["date"] = pd.to_datetime(old_df["date"]).dt.normalize()
                older = old_df[old_df["date"] < df["date"].min()]
                if not older.empty:
                    df = pd.concat([older, df], ignore_index=True)
            except Exception:
                pass
        df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        df.to_parquet(out_path, index=False)

        dfs[code] = df
        sources_used[code] = used
        intraday_updated[code] = did_intraday
        _log(
            f"  [ok] {code} ({name}): {len(df)} bars | {df['date'].iloc[0].date()} -> {df['date'].iloc[-1].date()} "
            f"| last close_raw={df['close_raw'].iloc[-1]:.4f} | source={used}"
        )
        time.sleep(0.15)

    if bs_logged_in and bs_module is not None:
        bs_module.logout()

    # Build explicit missing-day & quality audit report
    common_start = max(df["date"].min() for df in dfs.values())
    union_dates = sorted(
        set().union(*(set(df.loc[df["date"] >= common_start, "date"]) for df in dfs.values()))
    )
    union_index = pd.DatetimeIndex(union_dates)

    ticker_reports: dict[str, Any] = {}
    for asset in universe["assets"]:
        code = asset["code"]
        df = dfs[code]
        sub = df[df["date"] >= common_start]
        present = set(sub["date"])
        missing = [str(d.date()) for d in union_index if d not in present]
        zero_vol = int((sub["volume"].fillna(0) <= 0).sum())
        pct_hfq = sub["close_hfq"].pct_change().abs()
        extreme_moves = int((pct_hfq > 0.115).sum())

        last_close_raw = float(df["close_raw"].iloc[-1])
        ticker_reports[code] = {
            "name": asset["name"],
            "c_class_code": asset["c_class_code"],
            "c_class_name": asset["c_class_name"],
            "source": sources_used[code],
            "intraday_updated": intraday_updated[code],
            "start_date": str(df["date"].iloc[0].date()),
            "end_date": str(df["date"].iloc[-1].date()),
            "total_bars": int(len(df)),
            "common_window_bars": int(len(sub)),
            "missing_dates_count": len(missing),
            "missing_dates_sample": missing[:20],
            "zero_volume_bars": zero_vol,
            "extreme_hfq_move_gt_11_5pct": extreme_moves,
            "last_close_raw": round(last_close_raw, 4),
            "one_lot_cost_rmb": round(last_close_raw * 100.0, 2),
        }

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "common_start_date": str(common_start.date()),
        "latest_date": str(max(df["date"].max() for df in dfs.values()).date()),
        "union_trading_days_in_common_window": len(union_dates),
        "tickers": ticker_reports,
    }
    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    _log(f"\nData report saved to: {REPORT_PATH}")
    return report


def load_panel(common_window_only: bool = True) -> dict[str, pd.DataFrame]:
    """Load processed parquet files into aligned DataFrames keyed by field."""
    universe = load_universe()
    raw_dfs: dict[str, pd.DataFrame] = {}
    for asset in universe["assets"]:
        code = asset["code"]
        path = PROCESSED_DIR / f"{code}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run `python -m data.fetch` first.")
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        raw_dfs[code] = df.set_index("date").sort_index()

    common_start = max(df.index.min() for df in raw_dfs.values())
    all_dates = sorted(set().union(*(set(df.index) for df in raw_dfs.values())))
    idx = pd.DatetimeIndex([d for d in all_dates if (not common_window_only or d >= common_start)])

    fields = ["open_raw", "high_raw", "low_raw", "close_raw", "open_hfq", "high_hfq", "low_hfq", "close_hfq", "volume", "amount"]
    panel: dict[str, pd.DataFrame] = {}
    for field in fields:
        frame = pd.DataFrame({code: df[field].reindex(idx) for code, df in raw_dfs.items()}, index=idx)
        panel[field] = frame

    panel["is_trading"] = panel["close_raw"].notna() & (panel["volume"].fillna(0) > 0)
    for f_price in ["open_raw", "high_raw", "low_raw", "close_raw", "open_hfq", "high_hfq", "low_hfq", "close_hfq"]:
        panel[f_price] = panel[f_price].ffill()

    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch A-share ETF daily historical data.")
    parser.add_argument("--start", default="20140101", help="Start date YYYYMMDD (default: 20140101)")
    parser.add_argument(
        "--include-intraday",
        action="store_true",
        help="Merge live Tencent intraday quote (useful for 14:35 pre-close runs)",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "baostock", "tencent", "em"],
        default="auto",
        help="Preferred data source",
    )
    args = parser.parse_args()
    fetch_all(start_date=args.start, include_intraday=args.include_intraday, source=args.source)


if __name__ == "__main__":
    main()
