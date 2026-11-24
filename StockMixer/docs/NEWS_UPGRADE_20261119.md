# 行业参考补充与新闻接入更新

本次只修改新增市场信息的数据适配、映射及诊断脚本，没有修改 StockMixer 模型、价格窗口、损失函数和训练/评估实现。

## 行业参考匹配结果

| 数据集 | 原先未匹配 | 本次新增有来源参考 | 当前参考匹配/总数 | 仍待补充 |
|---|---:|---:|---:|---:|
| NASDAQ | 156 | 9 | 879/1026 | 147 |
| NYSE | 500 | 108 | 1345/1737 | 392 |
| SP500 | 0 | 0 | 474/474 | 0 |

不是全部 656 只都补齐。剩余 539 只中，362 只名称/类型资料指向基金或 ETF，94 只基金样式证券仍需核验工具类别，83 只仍缺公司经营行业证据。基金需要持仓及其历史行业暴露，不能把基金管理人的行业分配给基金；优先股、不同股类仍保持各自的 stock_uid、array_index 和代码后缀。

逐证券处置表：

`outputs/artifacts/news/industry_mapping/20261119_225503_NASDAQ_NYSE_SP500_industry_reference_supplement/all_656_dispositions.csv`

新字典包：`news_assets/industry_dictionary_20261119_reference_supplement`。原 587 个字典条目和代码不变，只增加来源固定、哈希校验的 117 条参考成员资料。根据精确历史 ticker 或规范化法律实体名核对，不采用模糊名称猜行业。

配置中的正式参考表：

`outputs/artifacts/news/industry_mapping/20261119_NASDAQ_NYSE_SP500_reference_v4`

参考成员没有连续历史有效期，不等于全部股票的历史行业已核验。当前 `reference_retrospective` 仅供探索性回溯；按日期核验的股票数量仍为 NASDAQ 9、NYSE 3、SP500 2。不能将参考数据用于宣称严格历史可交易的实验。

## 文章进入模型的过程

采集端在 JSON 的 `market_information` 保存行业字典代码/标准名称、影响范围、市场子范围、原文引文和版本信息。下游验证整套快照后，FinBERT 编码 `标题 + 摘要`，没有标题时自然回退为摘要。FinBERT 不负责选行业或找股票；具体分配由已核验的代码、股票轴、日期和成员表完成。

要统一只编码摘要也可另建缓存版本，但本次未改现有编码语义。旧新闻标题缺失不等于摘要不可用；摘要缺乏原文来源仍是质量限制，补字段无法弥补缺失的事实证据。

当前来源：

`D:\financial_data_project2\data_enriched\ready_exports\20261119_230446_US_GLOBAL_collector_ready_v1`

本次修复了 GLOBAL 新闻在 US 导出视图中因缺同内容 canonical 镜像被隔离的问题；只有镜像实际存在且哈希相同才接受。1942 篇成功导出新闻中，下游字段适配 ready 1941 篇，1 篇待复核。另有原批次 6 篇 needs_review 未进入导出。适配 ready 不等于最终可训练新闻。

旧 22 篇助手抽检已按逐文文本、正文哈希和全部已审查语义完全未变的条件重新绑定新元数据哈希；12 项限制保留，没有新增人工审批。新抽检路径：

`outputs/artifacts/news/acceptance/20261119_234000_US_GLOBAL_metadata_review_rebinding`

## 最新覆盖：编码前候选，不是最终有效输入

| 数据集 | 通道 | 训练 | 验证 | 测试 |
|---|---|---:|---:|---:|
| NASDAQ | company | 10 | 2 | 1 |
| NASDAQ | industry | 24 | 15 | 14 |
| NASDAQ | market | 28 | 13 | 8 |
| NYSE | company | 7 | 2 | 2 |
| NYSE | industry | 35 | 16 | 14 |
| NYSE | market | 27 | 13 | 8 |
| SP500 | company | 4 | 0 | 1 |
| SP500 | industry | 13 | 3 | 11 |
| SP500 | market | 46 | 13 | 18 |

按目标日期划分、按篇数去重；一篇可分配到多个通道。这里尚未应用全部 FinBERT 事件去重及最终面板验收，抽检限制可能继续降低可用数，不是新闻准确率或正式实验样本量。完整报告及逐文股票分配账本：

`outputs/artifacts/news/diagnostics/20261119_233331_NASDAQ_NYSE_SP500_checks/REPORT.md`

## 接下来如何运行

上游新采集与导出说明：`D:\financial_data_project2\NEWS_INLINE_JSON_AND_USAGE_20261119.md`。

`configs/stockmixer.yaml` 控制原始行情训练参数和总融合开关；`configs/llm.yaml` 控制新闻来源、行业表、通道、FinBERT、门槛及新增分支。现配置先做 NASDAQ，market+industry、原始复现训练逻辑、retrospective 时间口径，复用已核验 E0，冻结行情主干。原始训练逻辑存在训练候选覆盖前16个验证目标的问题，不能称为严格独立时间划分。

```powershell
conda activate stockmixer
cd D:\finance\model\StockMixer+llm\StockMixer
python main.py --step check
python main.py
```

完整入口会导入当前已配置快照、离线编码、训练期拟合 PCA、建立股票日面板、验收、训练、测试与预测。当前只执行了检查，没有运行新的全量编码或训练。新快照不会直接复用旧面板。

若后续导出新快照，请同步配置 `pipeline.retrace_artifact`；抽检记录含源哈希，不能将旧抽检无条件搬到新文章上。`scripts/23_rebind_news_reviews.py` 仅允许元数据变化，语义或正文变化必须重新复核。

## 稀疏问题的解决顺序

1. 已修复：字段直接落盘、GLOBAL 镜像保留、合法行业影响在严格模式转换中丢失、无效可选行业声明连带丢弃摘要等接入损失。
2. 补采真实新闻：上游 `news_backfill.yaml` 与 `plan_news_backfill.py` 已生成月度缺口任务；优先 NASDAQ 训练段空缺月份，补当时已发布的宏观、行业监管/供需和公司公告。本次尚未启动补采。
3. 建立基金历史持仓暴露，补公司行业证据与有效期；不把所有基金当作金融公司，不外推无证据的历史成员。
4. 补采后重新做 FinBERT、事件去重和最终验收。当前市场门槛仍为事件数 train/valid/test=15/5/3，活跃天数=30/10/10；不得为通过而下调。

新闻更多不保证收益更好。只有同股票池、同协议、同 E0、按验证集选模的融合/消融对照才能回答是否有提升。
