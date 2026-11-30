# StockMixer 实验结果与实验记录

每次训练与自动预测保存在同一个实验目录。预测CSV为 `predictions/predictions.csv`，训练指标为 `tables/metrics.json` 与 `tables/test_metrics.json`，预测元数据为 `tables/prediction_metrics.json`。

> 说明：各已归档实验目录中的 `logs/train.log` 受对应目录 `manifest.json` 哈希保护不可事后改写；下表已从各实验原始 `tables/metrics.json`、`tables/test_metrics.json` 及 `configs/` 中直接提取全精度数值，按当前 **5 位小数**（及 `Val` 4 位小数）统一补齐记录。

## 实验结果汇总（按运行时间排序）

| 实验目录 | 数据集 | 模式 / 通道 | 关键配置说明 | 状态 | BestEpoch | Val IC | Val RIC | Val P@10 | Val SR | Test IC | Test RIC | Test P@10 | TestSR | 预测行数 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [20261116_132645_NASDAQ_E0](20261116_132645_NASDAQ_E0/) | NASDAQ | E0 (`baseline`) | `original_reproduction`, `epochs=100` | 已完成 | 96 | .0477 | .3540 | .5409 | 3.1352 | .03442 | .35615 | .53502 | 1.64400 | 1026 |
| [20261116_140926_NYSE_E0](20261116_140926_NYSE_E0/) | NYSE | E0 (`baseline`) | `original_reproduction`, `epochs=100` | 已完成 | 91 | .0433 | .2418 | .5210 | 1.7097 | .01740 | .13217 | .50717 | 1.05649 | 1737 |
| [20261116_141007_SP500_E0](20261116_141007_SP500_E0/) | SP500 | E0 (`baseline`) | `original_reproduction`, `epochs=100` | 已完成 | 97 | -.0009 | -.0064 | .4913 | 0.1844 | .00958 | .11960 | .53693 | 2.02323 | 474 |
| [20261125_205822_NASDAQ_fusion_m](20261125_205822_NASDAQ_fusion_m/) | NASDAQ | fusion (`market`) | 旧超参：`lr=1e-4`, `alpha=0.1`, `backbone_state` | 已完成 | 15 | .0476 | .3532 | .5409 | 3.0768 | .03439 | .35716 | .53460 | 1.70105 | 1026 |
| [20261125_224532_NASDAQ_fusion_m](20261125_224532_NASDAQ_fusion_m/) | NASDAQ | fusion (`market`) | 同上配置重跑并自动保存 `configs/llm.yaml` | 已完成 | 15 | .0476 | .3532 | .5409 | 3.0768 | .03439 | .35716 | .53460 | 1.70105 | 1026 |
| [20261126_023525_NASDAQ_fusion_i](20261126_023525_NASDAQ_fusion_i/) | NASDAQ | fusion (`industry`) | 旧超参：`lr=1e-4`, `alpha=0.1`, `use_embedding=false`, `event_date` | 已完成 | 7 | .0477 | .3558 | .5421 | 3.1888 | .03432 | .35305 | .53502 | 1.52632 | 1026 |
| [20261126_113326_NASDAQ_fusion_i_new](20261126_113326_NASDAQ_fusion_i_new/) | NASDAQ | fusion (`industry`, `_new`) | `lr=5e-4`, `alpha=1.0`, `wd=1e-3`, `active_news_loss=true`, `backbone_state_demeaned`, `gate_bias_init=0` | 已完成 | 6 | .0478 | .3553 | .5409 | 3.1762 | .03437 | .35404 | .53544 | 1.56101 | 1026 |
| [20261126_142345_NASDAQ_fusion_c_new](20261126_142345_NASDAQ_fusion_c_new/) | NASDAQ | fusion (`company`, `_new`) | 同上 `_new` 超参，8-K 公司通道，`use_embedding=false`, `seed=12345678` | 已完成 | 23 | .0475 | .3537 | .5413 | 3.2528 | .03521 | .36635 | .54093 | 1.98378 | 1026 |
| [20261126_153054_NASDAQ_fusion_m_new](20261126_153054_NASDAQ_fusion_m_new/) | NASDAQ | fusion (`market`, `_new`) | 同上 `_new` 超参，`market` 通道 | 已完成 | 29 | .0424 | .3117 | .5310 | 2.5258 | .03345 | .35796 | .53629 | 1.08319 | 1026 |
| [20261126_154326_NASDAQ_fusion_c_seed42](20261126_154326_NASDAQ_fusion_c_seed42/) | NASDAQ | fusion (`company`, `_new`) | 同 `c_new`，`seed=42` | 已完成 | 24 | .0476 | .3540 | .5405 | 3.1545 | .03509 | .36450 | .53840 | 1.76611 | 1026 |
| [20261126_155746_NASDAQ_fusion_c_seed2026](20261126_155746_NASDAQ_fusion_c_seed2026/) | NASDAQ | fusion (`company`, `_new`) | 同 `c_new`，`seed=2026` | 已完成 | 30 | .0475 | .3537 | .5417 | 3.3065 | .03527 | .36748 | .54051 | 1.94208 | 1026 |
| [20261126_194703_NASDAQ_fusion_c_emb16](20261126_194703_NASDAQ_fusion_c_emb16/) | NASDAQ | fusion (`company`, `emb16`) | 同 `c_new`，`use_embedding=true`, `pca=16` (`news_dim=24`), `seed=12345678` | 已完成 | 23 | .0477 | .3548 | .5405 | 3.3688 | .03519 | .36614 | .54093 | 1.99364 | 1026 |

> E0 与 `_new` 之后全部 NASDAQ 实验的论文风格汇总图表已保存于：[nasdaq_new_comparison.png](reports/20261127_000630_NASDAQ_fusion_new_summary/nasdaq_new_comparison.png)（含 SVG 与 CSV 溯源）。

### NASDAQ 有新闻日测试子集对照（`news_subset`，仅报告不参与选模）

| 实验目录 | 通道 | 测试活跃单元 / 天数 | `mse_diff` (`final-base`) | `dir_acc` (`final / base`) | `RankIC` (`final / base`) | `days_top10_changed` |
|---|---|---:|---:|---:|---:|---:|
| [20261125_205822_NASDAQ_fusion_m](20261125_205822_NASDAQ_fusion_m/) | `market` | 87884 / 86 | -8.3758e-07 | .50704 / .53118 | .04922 / .04918 | 36 |
| [20261125_224532_NASDAQ_fusion_m](20261125_224532_NASDAQ_fusion_m/) | `market` | 87884 / 86 | -8.3758e-07 | .50704 / .53118 | .04922 / .04918 | 36 |
| [20261126_023525_NASDAQ_fusion_i](20261126_023525_NASDAQ_fusion_i/) | `industry` | 3119 / 171 | +4.0351e-06 | .49577 / .55081 | .04395 / .04483 | 25 |
| [20261126_113326_NASDAQ_fusion_i_new](20261126_113326_NASDAQ_fusion_i_new/) | `industry` | 3119 / 171 | +5.9685e-07 | .52280 / .55081 | .04440 / .04483 | 22 |
| [20261126_142345_NASDAQ_fusion_c_new](20261126_142345_NASDAQ_fusion_c_new/) | `company` | 40821 / 237 | -5.9882e-06 | .50914 / .51029 | .04161 / .04070 | 202 |
| [20261126_153054_NASDAQ_fusion_m_new](20261126_153054_NASDAQ_fusion_m_new/) | `market` | 87884 / 86 | -5.5612e-06 | .52908 / .53118 | .04596 / .04918 | 86 |
| [20261126_154326_NASDAQ_fusion_c_seed42](20261126_154326_NASDAQ_fusion_c_seed42/) | `company` | 40821 / 237 | -5.1454e-06 | .50944 / .51029 | .04147 / .04070 | 190 |
| [20261126_155746_NASDAQ_fusion_c_seed2026](20261126_155746_NASDAQ_fusion_c_seed2026/) | `company` | 40821 / 237 | -6.5420e-06 | .50924 / .51029 | .04165 / .04070 | 207 |
| [20261126_194703_NASDAQ_fusion_c_emb16](20261126_194703_NASDAQ_fusion_c_emb16/) | `company` | 40821 / 237 | -6.1230e-06 | .50971 / .51029 | .04158 / .04070 | 202 |

行情、新闻缓存位于 `artifacts/`，工作流和核验报告位于 `reports/`。

旧的分离预测目录已逐字节归档到 [历史预测证据](archive/20261116_213325_NASDAQ_NYSE_SP500_layout_migration/)。训练权重、原始训练证据、历史指标和预测CSV字节未改变。迁移前的根manifest和工作流记录保存在 [迁移备份](reports/20261116_213325_NASDAQ_NYSE_SP500_layout_migration/backup/)。

`_artifact`、`_prediction_artifact` 和 manifest 用于完整性验证，请勿手动改写。
