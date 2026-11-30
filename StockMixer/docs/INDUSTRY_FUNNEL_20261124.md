# 行业通道漏斗排查（2026-11-24）

工具：`python scripts/24_industry_funnel.py --panel <..._preparation/<DATASET>_panel> [--output report.json]`，只读，逐级统计从快照到面板有效单元的损失。

## 当前 NASDAQ 面板（`pipelines/20261118_102410_NASDAQ_preparation`，快照 `20261117_162900_US_GLOBAL_industry_v2`）

| 步骤 | 数量 |
|---|---|
| S1 快照文章 | 1903 |
| S2 发布于行情轴内（2013-01-02..2017-12-08） | 917 |
| S3 上游影响范围标签含 industry | 506 |
| **S4 上游有结构化 industry_impacts（字典代码+作用域引文+机制）** | **9** |
| S5 通过作用域复核/置信度的行业关系（文章） | 9 |
| S6 关系代码在本数据集有成员 | 5 |
| S7 成员关系在事件日期有效 | 3 |
| S8 面板有效单元（股票×日） | 45（训练 35 / 验证 0 / 测试 10） |

## 两个瓶颈

1. **上游结构化抽取（S3→S4，506→9）**：旧快照中绝大多数文章只有宽泛的 industry 标签，没有通过证据校验的行业影响。
   - 新的 retrace 导出 `ready_exports/20261119_230446_US_GLOBAL_collector_ready_v1`（`llm.yaml` 已指向）在同一窗口内有 **109 篇**带 industry_impacts，代码分布：TRSR 92、SEC-SIC 67、SP500-SECTOR 33（按影响计）。
2. **成员关系（S5→S7）**：面板使用的 SEC-SIC 历史主数据只有 **30 行、9 只股票、3 个银行/金融代码**，且每条只在**单日有效**（`dated_filing_observation_only_no_interval_interpolation`）。半导体 3674、汽车 3711 等代码没有任何成员。

## 预估改善

用新导出 + `industry_membership_mode: reference_retrospective`（TRSR 数据集参考行业，覆盖全部 NASDAQ 股票）：约 **58 篇 → 841 个股票链接 → 约 4,200 个股票×日单元**（5 交易日回看的上界，未扣除重叠和时间门槛），约为现在的 90 倍。仍为 retrospective 口径，不能作为 PIT。

## 后续动作（按顺序）

1. 对新快照运行 `main.py --step prepare`，再用本脚本复核实际漏斗。
2. SEC-SIC 类影响（67 条）需要 SEC-SIC 成员：上游 `edgar_8k.py` 已为每个核验 CIK 记录当前 SIC（`cik_resolution.jsonl`），并在每份 8-K 索引页记录当时 SIC（`filings_8k.jsonl`，带日期的观察）。
   - 建议的有效期规则：同一 CIK 相邻两次观察 SIC 相同，则两者之间视为有效（区间插值）。现规则禁止插值，是否放宽需要你决定。
3. PCA 目前只用 41 篇训练文章拟合，覆盖率上来后重建面板时会同步改善。
