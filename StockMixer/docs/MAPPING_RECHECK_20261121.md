# 字典匹配复核与股票行业映射补充

项目：`D:\finance\model\StockMixer+llm\StockMixer`。本轮只修改新闻数据映射和校验，不改变StockMixer结构、行情数组、损失、训练测试逻辑或参数。

## 已核验的对应链路

1. 股票轴：按各数据集 `stock_uid + array_index + dataset_ticker` 独立核对，不把代码或其他数据集下标直接用作数组位置。
2. 行业身份：必须同时匹配 `industry_standard + industry_version + industry_code`，并核对 `industry_key` 和字典SHA。SIC、原数据TRSR分类、SP500板块不能只凭文字相近互换代码。
3. 来源：分类必须能在被哈希固定的原始CSV、SEC官方JSON或绑定发行人CIK的申报信息中重新读出。来源标签、字段名、证券名称及具体股类均需一致。
4. 新闻：语义审核标记不能代替审计证据。带 `semantic_evidence_v2` 的行业选择必须回放同版本审计，不再允许审核失败后退回关键词命中来通过。
5. 历史：新增的当前SEC分类全部为reference_only，历史有效起止为空，不能自动成为2013—2022年的已核验历史身份或行业关系。

## 本轮修复

- 原行业展示表的NASDAQ/NYSE名称为空，并不意味着数组股票没有名称来源。新版表带入既有来源支持的证券名称、公司名称（适用时）、证券类型、名称来源及哈希，3,237个证券条目均可查看。
- 补充分类现在核对目标目录的证券UID、下标、代码及发行人名称；拒绝布尔值冒充数组下标和自行补造历史有效期。
- 跨分类关系要求SP500分类来自Sector列、TRSR分类来自industry列，不能任意选CSV的其他文字列冒充行业。基金和ETF不能被自动赋予管理公司的经营行业或持仓暴露。
- 同一股类的点号/横线仅作明确转换，例如BF.B对应来源BF-B；A、B股和普通股/优先股不被合并。
- SEC申报可能同时列出报告人和被持股公司。本次真实资料中，Preferred Bank的13G由State Street提交，页面SIC属于State Street；Tortoise的资料也含另一报告机构的SIC。新校验要求SIC位于目标CIK自己的公司区域，缺少就拒绝。历史主数据读取同步加入归属核验。
- 新版映射除了校验文件哈希，也独立重建全部参考成员并比较，防止成员表或反向索引与原始来源不一致。

## 补充结果

本轮新增40条分类关系，涉及38个数据集证券条目，其中6个NYSE条目原先没有参考行业。40条不能解释成40只新股票或40篇新新闻；同一公司可出现在不同数据集或具有不同分类体系。

|数据集|证券数|有名称|有参考行业：之前→现在|仍缺参考行业|新增分类关系|
|---|---:|---:|---:|---:|---:|
|NASDAQ|1026|1026|879→879|147|11|
|NYSE|1737|1737|1345→1351|386|13|
|SP500|474|474|474→474|0|16|

新增首次分类：NYSE的BF.A、BF.B、MOG.A、MOG.B、SPB、BRK.B。例：INTC、TXN、NVDA补入SEC-SIC半导体分类；AAPL、MSFT、AMZN等增加自身官方SIC参考。原有TRSR/SP500分类保留，未推断一套全局SIC到其他行业的交叉表。

字典仍为原587个条目，行业代码及taxonomy SHA未改：`0a2ff3ea0ccfcc93c928c40a72f59d11f8d096204bcea7db6eba6abf60272758`。上游现有字典代码和旧新闻无需为本次成员关系补充而重新Qwen或retrace。

## 文件位置与含义

新字典证据包：

`news_assets/industry_dictionary_20261121_mapping_v2`

新映射：

`outputs/artifacts/news/industry_mapping/20261121_NASDAQ_NYSE_SP500_reference_v6`

以NASDAQ为例，NYSE和SP500文件同样命名：

|文件|用途|
|---|---|
|NASDAQ_stock_industry.csv|每只证券一行：名称、类型、数组位置、主要参考行业和历史核验状态|
|NASDAQ_reference_experiment_memberships.jsonl|全部参考成员；同一证券可在不同分类体系下出现多行，含代码、版本、来源、时间与状态|
|NASDAQ_industry_to_stocks.json|兼容旧流程的主要参考分类反向表|
|NASDAQ_all_industry_to_stocks.json|包括原有补充分类和本轮分类的完整行业→股票反向表，查询全部行业传播对象应看此文件|
|reference_experiment_memberships.jsonl|三个数据集合并的参考成员表|
|verified_industry_memberships.jsonl|原有有日期证据的历史观察，与无日期参考分开|

配置仅更新 `configs/llm.yaml` 的 `industry_dictionary.directory` 和 `industry_dictionary.output`。公司/行业/市场开关、置信度、新闻5日窗口、融合学习率及原主干参数未变。公司通道仍关闭；有名称参考不等于新闻已通过历史公司身份匹配。

官方源材料与请求清单：`outputs/artifacts/news/mapping_sources/20261121_SEC_reference`。本轮有限读取40次SEC目录/公司JSON及19份申报索引；无付费新闻搜索、Qwen、FinBERT或正式训练。实际请求数以discovery、complementary_discovery及index_discovery记录为准。

复核、补充明细与剩余缺口：

`outputs/artifacts/maintenance/20261121_mapping_enrichment`

其中 `mapping_report.json` 是新旧覆盖比较，`package_report.json` 是40条关系及拒绝原因，`unmatched_stock_industry.csv` 是剩余533条证券缺口，`regression.log` 是完整回归。备份配置和代码保存在此目录；旧映射与字典版本没有覆盖。

## 如何使用

采用新映射应新建新闻准备版本：

```powershell
conda activate stockmixer
cd D:\finance\model\StockMixer+llm\StockMixer
python main.py --step check
python main.py --new
```

不需要重采新闻或全量retrace。旧面板没有包含新关系，必须重建关系和面板；文本未改变时能否复用FinBERT向量，由缓存输入哈希和版本校验决定。主干E0是否复用仍按原有校验执行，不能因新闻变动自动复用不兼容权重。

## 仍存在的边界

有日期核验的股票观察覆盖仍为NASDAQ 9、NYSE 3、SP500 2；本轮没有将其扩展成连续历史。当前启用reference_retrospective，因此新参考关系只供明确的回溯探索。严格历史模式仍需对应日期的身份和行业证据。

基金、ETF、部分投资公司及缺少可靠行业的证券保持未匹配。SEC接口有不少空SIC，这不是自动填默认值的理由。新增参考分类不代表新增有效新闻已进入训练，也不保证收益改善；仍须通过FinBERT、事件去重、时间窗口及最终面板验收。
