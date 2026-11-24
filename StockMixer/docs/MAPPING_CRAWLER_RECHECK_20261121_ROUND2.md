# 股票与行业映射扩充及采集逻辑核验（2026-11-21，第二轮）

本轮修改上下游新闻映射及一致性检查。StockMixer主干、行情数组、损失、训练/验证/测试逻辑及参数没有修改；未启动采集、retrace、Qwen、FinBERT或正式训练。

## 本轮补充与覆盖

|数据集|证券数|有来源名称|有参考行业|仍缺参考行业|全部参考分类关系：前→后|本轮新增关系|
|---|---:|---:|---:|---:|---:|---:|
|NASDAQ|1026|1026|879|147|976→996|20|
|NYSE|1737|1737|1351|386|1597→1621|24|
|SP500|474|474|474|0|931→956|25|

本轮新增69条SEC-SIC关系，官方资料请求60次，12条候选的SIC为空/无效而未采用。新增关系增加已有股票的标准分类可用性，没有降低剩余533条无参考行业证券的缺口。不能把关系条数解释为新增新闻数或新增股票数。表中的关系数包括原TRSR分类、SP500板块及有来源补充分类。

证券名称、股票代码、数组下标与行业关系分开管理。3,237个数据集证券条目有可查询的来源名称；名称参考不自动证明历史公司新闻身份。公司通道仍关闭，启用通道仍为market和industry。

所有新增SEC关系为reference_only，valid_from/valid_to为空、historical_validity_verified=false。有日期核验的原历史观察仍为NASDAQ 9、NYSE 3、SP500 2只证券，不能解释成整个回测期都有连续行业证据。当前reference_retrospective仅供明确标记的回溯探索；verified_historical不会使用这些新增无日期关系。ETF、基金不按管理人SIC推断持仓行业。

## 文件与配置

- 新证据包：`D:/finance/model/StockMixer+llm/StockMixer/news_assets/industry_dictionary_20261121_expanded_v3`。
- 新映射目录：`D:/finance/model/StockMixer+llm/StockMixer/outputs/artifacts/news/industry_mapping/20261121_NASDAQ_NYSE_SP500_reference_v7`。
- SEC原始JSON、URL、获取时刻及哈希：`D:/finance/model/StockMixer+llm/StockMixer/outputs/artifacts/news/mapping_sources/20261121_expansion_round2`。
- 覆盖及逐条证据报告：`D:/finance/model/StockMixer+llm/StockMixer/outputs/artifacts/maintenance/20261121_round2_mapping_crawler`。
- 未匹配名单：上述维护目录的`unmatched_stock_industry.csv`，不能通过默认行业填充。

三个数据集分别使用同名文件前缀，例如NASDAQ：

|文件|用途|
|---|---|
|NASDAQ_stock_industry.csv|一只证券一行；名称、代码、array_index、主要参考行业与核验状态|
|NASDAQ_reference_experiment_memberships.jsonl|全部参考成员及来源证据；同一股票可在不同分类体系中出现多行|
|NASDAQ_all_industry_to_stocks.json|完整的行业→数据集股票反向索引；查询新增SIC关系使用此表|
|NASDAQ_industry_to_stocks.json|主要参考行业兼容索引，不能据此判断补充SIC是否存在|
|issuer_name_observations.jsonl（字典包内）|来源名称对照供审查；不自动批准公司新闻或历史身份|

已将configs/llm.yaml的industry_dictionary.directory和industry_dictionary.output切换到新版，其他配置未变，并保留切换前备份。字典仍为587项，taxonomy SHA为`0a2ff3ea0ccfcc93c928c40a72f59d11f8d096204bcea7db6eba6abf60272758`。上游使用相同代码集合，未改上游字典和Qwen规则，不需要为本次成员补充重新retrace。

## 检查与修复的逻辑

1. 证券严格按dataset、stock_uid、array_index、ticker及发行人名称验证；点号与横线股类只做明确转换，不合并A/B股。SEC公司JSON的CIK、ticker、名称和SIC必须共同吻合固定来源。
2. 行业按分类体系、版本、代码、字典SHA联合匹配。SEC-SIC、TRSR行业、SP500板块保持独立，不凭名称相似自动跨体系转换。Qwen只能选字典提供的代码，程序回填标准名。FinBERT只负责文本表示，不负责猜行业或选择股票。
3. 已有semantic_evidence_v2允许通过有证据的语义行业判断，保留字典代码、原文引句、范围判断、置信度和同版本审计校验；语义失败不能退回关键词命中自动放行。本轮没有进一步降低阈值。
4. 修复重复入队可能以较晚first_seen_at覆盖最早发现时间的问题，时区先统一UTC；历史未知时间不补造。
5. 上游保存校验增加inline影响范围、classification_contract与审计互校。下游同时核对这两项、source_id/URL/发布时间和禁止自批历史身份；即使重新计算哈希，不一致信息也不能直接入训练。
6. 冻结导出前后比较US/GLOBAL新闻文件清单，导出期间新增/删除新闻会明确拒绝发布，避免把遗漏数据的快照当作完整产物。正常采集和冻结导出需分开执行。
7. 映射发布后独立从来源重建三个数据集的成员及反向表再比较；不仅验证产物哈希。

## 验证结果与使用

上游637项、下游395项自动检查通过。对现有1,942篇导出新闻做真实适配：1,941篇ready，1篇因unsupported_language保持待复核，未新增拒收。既有导出固定的9,759份来源文件内容哈希全部保持一致。检查没有执行NLP推理或正式实验，不能解释为最终FinBERT面板验收通过。

```powershell
conda activate stockmixer
cd 'D:\finance\model\StockMixer+llm\StockMixer'
python main.py --step check
python main.py --new
```

第一条只检查准备状态；第二条在配置指导下新建准备版本、重新生成关系与面板，再按原流程训练测试。旧面板不会自动获得新增成员。文本编码能否复用由缓存文本哈希和版本校验决定。main.py若覆盖、时间或面板门槛不通过会停止，不能靠改哈希跳过。

本轮未恢复或停止任何用户任务。上游以后恢复采集按原暂停/恢复入口执行；若恢复器提示配置/代码不兼容，应按其新配置选项建立新运行版本，保留旧断点。新采集记录沿用12字段JSON、market_information及审计/短证据绑定的保存规则。本轮没有批量改写旧JSON。

剩余重点是533条缺可靠参考行业的证券、连续历史身份/行业覆盖以及有效历史新闻数量。新增当前分类不能解决新闻稀疏、也不保证预测提升，需面板最终覆盖及同口径E0/融合实测确认。
