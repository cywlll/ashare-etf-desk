"""
WeChat Push Notification via PushPlus (https://www.pushplus.plus/).
Free tier is plenty for 1 daily signal message + alerts.
Reads PUSHPLUS_TOKEN strictly from environment variable (never hardcoded).
Always saves a local preview to logs/last_wechat_preview.md for easy inspection.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
PREVIEW_PATH = ROOT_DIR / "logs" / "last_wechat_preview.md"
PUSHPLUS_ENDPOINT = "https://www.pushplus.plus/send"


def load_local_env() -> None:
    """Load .env into os.environ only if present locally (not committed to git)."""
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def send_wechat(title: str, content_md: str, token: str | None = None) -> dict[str, Any]:
    """Send markdown message to WeChat via PushPlus and always write local preview."""
    load_local_env()
    PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    preview_text = f"# {title}\n\n_生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_\n\n{content_md}\n"
    PREVIEW_PATH.write_text(preview_text, encoding="utf-8")

    tok = (token or os.environ.get("PUSHPLUS_TOKEN", "")).strip()
    if not tok:
        print(f"[notify] 未配置 PUSHPLUS_TOKEN，已跳过真实微信推送。消息预览已保存到: {PREVIEW_PATH}")
        return {"sent": False, "reason": "PUSHPLUS_TOKEN not configured", "preview_path": str(PREVIEW_PATH)}

    payload = {
        "token": tok,
        "title": title,
        "content": content_md,
        "template": "markdown",
    }
    try:
        resp = requests.post(PUSHPLUS_ENDPOINT, json=payload, timeout=15)
        data = resp.json()
        ok = resp.status_code == 200 and data.get("code") == 200
        if ok:
            print(f"[notify] 微信推送成功: {title}")
        else:
            print(f"[notify] 微信推送失败: HTTP {resp.status_code} | {data}")
        return {"sent": ok, "response": data, "preview_path": str(PREVIEW_PATH)}
    except Exception as exc:
        print(f"[notify] 微信推送网络异常: {exc}")
        return {"sent": False, "reason": str(exc), "preview_path": str(PREVIEW_PATH)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Test WeChat PushPlus notification.")
    parser.add_argument("--test", action="store_true", help="Send a test message to your WeChat")
    args = parser.parse_args()
    if args.test:
        send_wechat(
            title="【测试成功】你的 A 股 AI 量化提醒已接通",
            content_md=(
                "恭喜！你的 **PushPlus 微信推送** 已经配置成功。\n\n"
                "- 后续每个交易日下午 **14:35**，系统会自动推送当日模拟盘状态与 300 元操作建议。\n"
                "- 如果今天无操作，收到后直接划掉即可；如果提示调仓，在 **15:00 前** 打开支付宝花 10 秒跟单。\n"
            ),
        )
    else:
        print("Run `python -m notify.wechat --test` to test your WeChat notification.")


if __name__ == "__main__":
    main()
