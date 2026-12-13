# 独立核查员审计报告 (Verifier Report)

- **审计时间**: 2026-12-13 13:22:55
- **独立策略假设数 (去重且不含基准)**: `5` 个（`reports/trials.csv` 累计原始日志行 `24` 行）
- **多重检验全样本 t-stat 门槛 (Harvey-Liu-Zhu)**: `3.0` ｜ **样本外(3.75年) 95% 显著性门槛**: `1.96`

## 1. A 股回测引擎底线机制审计 (`backtests/engine.py`)

- ✅ **7天最小持有期拦截 (防C类1.5%惩罚费)**: PASS (sell delayed until hold_days=7)
- ✅ **涨停板买不进拦截 (+10%开盘)**: PASS (limit-up buy blocked, blocked_events=1)
- ✅ **传统券商最低5元佣金真实计费**: PASS (fee on 200.0 RMB buy = 5.1 RMB)

## 2. 候选策略逐项核查结论 (`strategies/etf_rotation.py`)

| 策略 | 防未来函数扰动测试 | 全样本 t-stat | 样本外(30%)年化 | 样本外夏普 | 样本外 t-stat | 样本外最大回撤 | 300元C类总费率 | 最终裁决 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 双动量避险轮动 (20日动量+60日趋势) (`dual_momentum_safe`) | PASS (0.000000e+00 diff under future price corruption) | 2.35 | 18.58% | 0.74 | 1.44 | -32.47% | 13.58% | **[REJECTED]** |
| 波动率调整动量轮动 (夏普排序+趋势过滤) (`vol_adjusted_momentum`) | PASS (0.000000e+00 diff under future price corruption) | 2.09 | 16.68% | 0.76 | 1.47 | -31.13% | 13.26% | **[REJECTED]** |
| 多资产分散趋势择时 (日频检查) (`trend_multi_asset`) | PASS (0.000000e+00 diff under future price corruption) | 2.86 | 12.94% | 1.25 | 2.42 | -10.42% | 4.45% | **[REJECTED]** |
| 半月多资产趋势避险 (60日均线+波动上限+每月1日/15日调仓) (`trend_biweekly_safe`) | PASS (0.000000e+00 diff under future price corruption) | 3.26 | 8.14% | 1.07 | 2.06 | -7.84% | 1.99% | **[REJECTED]** |
| 月度多资产趋势避险 (60日均线+波动上限+每月首个交易日调仓) (`trend_monthly_safe`) | PASS (0.000000e+00 diff under future price corruption) | 3.71 | 8.89% | 1.18 | 2.29 | -6.57% | 1.47% | **[ACCEPTED]** |

## 3. 逐项详细说明

### `dual_momentum_safe` — [REJECTED]
- 拒绝原因：13年全样本 t-stat 2.35 < 多重检验门槛 3.0 (独立假设数 N=5)
- 拒绝原因：样本外夏普 0.74 < 0.8 门槛
- 拒绝原因：样本外(3.75年) t-stat 1.44 < 95%显著性门槛 1.96
- 拒绝原因：样本外最大回撤 -32.47% 超过 -18% 上限
- 拒绝原因：样本外年均交易 53.1 次过高，不符合低频要求
- 拒绝原因：300元C类模式样本外费用占比 13.58% > 5%

### `vol_adjusted_momentum` — [REJECTED]
- 拒绝原因：13年全样本 t-stat 2.09 < 多重检验门槛 3.0 (独立假设数 N=5)
- 拒绝原因：样本外夏普 0.76 < 0.8 门槛
- 拒绝原因：样本外(3.75年) t-stat 1.47 < 95%显著性门槛 1.96
- 拒绝原因：样本外最大回撤 -31.13% 超过 -18% 上限
- 拒绝原因：样本外年均交易 55.2 次过高，不符合低频要求
- 拒绝原因：300元C类模式样本外费用占比 13.26% > 5%

### `trend_multi_asset` — [REJECTED]
- 拒绝原因：13年全样本 t-stat 2.86 < 多重检验门槛 3.0 (独立假设数 N=5)
- 拒绝原因：样本外年均交易 81.3 次过高，不符合低频要求

### `trend_biweekly_safe` — [REJECTED]
- 拒绝原因：样本外年均交易 37.9 次过高，不符合低频要求

### `trend_monthly_safe` — [ACCEPTED]
- 所有防未来函数、A 股交易机制、样本外风控与低换手门槛全部通过。
