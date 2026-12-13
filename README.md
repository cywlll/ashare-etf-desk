# A 股 ETF 低频量化研究与微信自动提醒系统（300 元验证版）

这是一套按照「**AI 只做研究与写代码、纯代码做确定性执行、硬风控墙兜底、零服务器费用**」原则搭建的 A 股 ETF 低频量化系统。

## 核心特点
- **0 元运行成本**：数据使用免费开源 `AkShare` + `Baostock`，定时托管使用 **GitHub Actions 免费额度**，微信提醒使用 **PushPlus 免费版**。
- **零 AI 调用的实盘信号**：每日 14:35 信号计算与风控检查 100% 由确定性 Python 代码执行，不烧 AI API 费、无幻觉风险。
- **严格防作弊研究体系**：70% 训练 / 30% 样本外切分、`T` 日收盘算信号 → `T+1` 日开盘价成交、T+1 限制、涨跌停拦截、C 类基金满 7 天免赎回费、全量实验台账 `reports/trials.csv` 与独立防未来函数审计。
- **双账本自动对账**：同时自动维护 **10 万元标准模拟盘**（验证策略真实水平）和 **300 元微型账本**（生成精确到基金代码的支付宝/天天基金 10 秒跟单指令）。

---

## 小白 10 分钟上手指南（全免费云端自动推送到微信）

### 第 1 步：免费获取微信推送 Token（2 分钟）
1. 用电脑或手机打开 [PushPlus 推送加官网](https://www.pushplus.plus/)，用**微信扫码登录**并关注它的公众号（不关注收不到消息）。
2. 登录后在首页找到你的 **`Token`**（一串字母数字），复制保存好。

### 第 2 步：在本地测试一下微信能不能收到消息（可选，1 分钟）
1. 把项目里的 `.env.example` 复制一份改名为 `.env`。
2. 打开 `.env`，把刚刚复制的 Token 填到 `PUSHPLUS_TOKEN=` 后面并保存。
3. 在本项目目录运行测试命令：
   ```powershell
   .venv\Scripts\python.exe -m notify.wechat --test
   ```
   如果手机微信立刻弹出一张测试卡片，就彻底通了！

### 第 3 步：上传到 GitHub 私有仓库，开启永久免费自动推送（5 分钟）
1. 登录 [GitHub](https://github.com)，右上角点 `+` → `New repository`，仓库名填 `ashare-etf-desk`，可见性选 **Private（私有）**，点创建。
2. 把本文件夹里的代码推送到刚创建的私有仓库（注意：`.env` 已被 `.gitignore` 自动忽略，**绝不会**泄露你的密钥）。
3. 进入你的 GitHub 仓库页面，点击顶部 **`Settings`** → 左侧 **`Secrets and variables`** → **`Actions`** → 点击绿色按钮 **`New repository secret`**：
   - **Name** 填：`PUSHPLUS_TOKEN`
   - **Secret** 填：你刚才在 PushPlus 复制的那串 Token
   - 点击 **`Add secret`** 保存。
4. 点击仓库顶部的 **`Actions`** 标签页，点开 **`A股 ETF 每日自动信号与微信推送`** → 点右侧 **`Run workflow`** 手动触发试跑一次。
5. 等约 1 分钟，你的微信就会收到第一张**真实行情的模拟盘日报**！以后每个周一到周五下午 **14:35** 都会自动发给你。

---

## 日常怎么跟着 300 元实盘操作？
- **第 1~2 周（0 元观察期）**：收到微信后先不花钱，观察推送是否准时、模拟盘表现如何。
- **第 3 周起（投入 300 元）**：
  - 每天 **14:35** 看一眼微信：
    - 提示 **✅ 无需操作**：直接划掉手机，什么都不用干。
    - 提示 **🔔 调仓提醒**：在 **15:00 前** 打开支付宝 / 天天基金，按消息里给的 **C 类基金代码**（如 `006131`、`000217` 等）操作卖出/买入（系统已锁定持有满 7 天，避免 1.5% 短期赎回费）。

---

## 常用本地命令一览

```powershell
# 1. 拉取最新 5 只核心 A 股 ETF 历史日线数据
.venv\Scripts\python.exe -m data.fetch

# 2. 运行严格 70/30 样本内外回测（生成 reports/backtest_report.html 与 reports/trials.csv）
.venv\Scripts\python.exe -m backtests.engine

# 3. 运行独立核查员审计（防未来函数扰动测试 + 多重检验审计 -> reports/verify_report.md）
.venv\Scripts\python.exe -m backtests.verify

# 4. 试运行今日信号与微信推送（--dry-run 不改账本；去掉 --dry-run 则更新模拟盘账本）
.venv\Scripts\python.exe -m live.run --fetch --include-intraday --dry-run

# 5. 运行风控闸单元测试
.venv\Scripts\python.exe tests\test_risk_gate.py
```

---

## 项目目录说明
- `AGENTS.md`：AI 量化研发铁律（70/30 切分、防未来函数、严禁触碰实盘和风控墙）
- `data/universe.json`：5 只核心 ETF 与对应的支付宝 C 类联接基金代码映射
- `data/fetch.py`：免费多源行情抓取器（AkShare 东财 → Baostock → Sina 自动容灾）
- `strategies/etf_rotation.py`：低频透明策略库（双动量避险 / 波动率调整动量 / 多资产趋势）
- `backtests/engine.py`：A 股特化回测引擎 + 3 种费率对比 + 离线 HTML 可视化报告
- `backtests/verify.py`：独立核查员审计脚本
- `risk/gate.py`：硬风控墙（回撤熔断、单日波动保护、C 类 7 天防惩罚费锁仓、涨跌停拦截）
- `live/run.py`：纯代码每日信号、双账本记账与微信提醒主程序
- `notify/wechat.py`：PushPlus 微信推送模块
- `prompts/`：供后续用 AI 迭代新策略与复核的完整提示词模板
- `.github/workflows/daily_trade.yml`：GitHub Actions 免费定时自动运行配置

> ⚠️ **风险提示**：本项目为个人量化流程学习与模拟验证工具，历史回测不代表未来收益，任何实盘投资决策与风险均由使用者本人承担。
