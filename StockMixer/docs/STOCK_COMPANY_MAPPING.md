# 三个数据集的股票、证券与公司名称对应表

已补齐 3237 个数据集行号的名称参考。一个 `dataset + array_index` 对应一个原始 `ticker` 和 `stock_uid`，顺序与冻结股票轴一致；没有名称空缺，也没有合并或重排原数组。

| 数据集 | 证券行数 | 原基础表有名称 | 新表有名称 | 名称空缺 | 行号错位 |
|---|---:|---:|---:|---:|---:|
| NASDAQ | 1026 | 109 | 1026 | 0 | 0 |
| NYSE | 1737 | 308 | 1737 | 0 | 0 |
| SP500 | 474 | 474 | 474 | 0 | 0 |

## 看哪个文件

- [全部证券名称表](stock_company_mapping.csv)：用 Excel 打开，UTF-8 BOM 编码。筛选 `dataset` 后按 `array_index` 排序即可查看数组对应关系。
- [产物索引](stock_company_mapping_index.json)：记录本次不可变产物目录和校验值；该目录 `catalog` 下另有 `NASDAQ_stock_company.csv`、`NYSE_stock_company.csv`、`SP500_stock_company.csv`。
- 该目录 `catalog/name_evidence.jsonl`：每条证券选中的来源、来源行号、所有候选名称及证据。候选中的新旧名称没有自动作为新闻别名使用。
- 该目录 `sources`：下载的原始名录、ETF 公告 PDF 与文本、版本信息和 SHA256；`sources/limitations.json` 记录抓取限制。
- 原 [stock_identity_mapping.csv](stock_identity_mapping.csv) 保留不变；它仍然用于原有股票轴和实验校验。新增表补充名称信息，不替换训练输入。

## 字段怎么用

| 字段 | 含义 |
|---|---|
| `dataset`、`array_index` | 数据集和从 0 开始的数组股票行号 |
| `ticker`、`stock_uid` | 原股票代码和原身份标识，未改动 |
| `security_name` | 证券名称；优先股附带独立 ticker，防止不同证券类别混淆 |
| `issuer_or_fund_name` | 推荐用于展示的发行人或基金名称，本次全部非空 |
| `company_name` | 公司名称参考；ETF、基金不硬填成普通公司，因此此列允许为空 |
| `instrument_type` | 来源或名称所支持的证券类型参考；`equity_or_other_security_reference` 不代表已核验为普通股 |
| `source_url`、`source_locator`、`source_file_sha256` | 名称来源网址、定位和缓存文件校验值 |
| `name_reference_date` | 名录或公告的参考日期；空值不等于具有全历史有效期，细节见证据文件 |
| `sample_start`、`sample_end` | 当前模型实际使用的数据时间范围 |
| `historical_period_verified` | 是否已经核验整个历史区间，本次均为 false |
| `company_news_auto_approved` | 是否由该表自动批准公司新闻接入，本次均为 false |

例如 NASDAQ 第 1 行是 AAON → AAON, Inc.；AAPL 在 NASDAQ 第 2 行、SP500 第 423 行，不能跨数据集复用行号。POOL 在 NASDAQ 第 720 行、SP500 第 0 行。同一公司可能发行多种证券，“一行对应一只证券”不要求公司名称唯一。

## 名称补齐与历史身份核验的区别

**本次完成的是数组行号 → ticker → 有来源的公司/证券名称参考。历史全区间身份与行业有效期仍须分别核验。** 名称表不能直接当作公司新闻路由表或历史行业成员表。

优先使用样本期内名录和公告；缺项再使用较晚名录，并保留日期、候选名称和来源。例如 AABA 的名称参考来自 2020 年名录，不能据此把 Altaba 这个名称无条件回填整个 2013—2017 年期间。TCF 的公司重组、旧代码与新代码也不能只靠同名匹配。

ETF、基金是数据集中的真实证券，而非无法对应的股票。CIU、CRED、CSJ 已按 Nasdaq 2017 年 iShares 公告对应到基金；不要将这些证券的新闻简单等同于基金管理公司自身的新闻。NYSE 的 TCF-C 单独保留，代码后缀不推断法律上的优先股系列。

本次没有启用公司通道，没有修改历史行业成员、市场新闻面板、训练配置、模型结构、损失、评估或已有权重；现有训练仍使用经过审核的原主数据。

## 来源与限制

1. [2016 年 Nasdaq 公司名录公开归档](https://gist.github.com/dannguyen/4580aa23715d3b1bf1e065de76005980)，固定版本 `5f42ad2ed93cbc65a9781f8ed7ead2c3cc65fed9`。属于第三方保存的历史参考，不等同于每个证券全历史身份的官方认证。
2. [公开名称表仓库](https://github.com/Deamoner/ultimate-stock-machine-learning-training-dataset)，固定提交 `5a39c4d8e81ebfb23f86f3c426a52e860568d4db`，提交日期 2020-05-29；日期用于版本说明，不伪装为样本期历史观测。
3. [Nasdaq iShares 2017 年公告](https://www.nasdaqtrader.com/content/newsalerts/2017/infocircular/iShares%20Circular%20August%202017.pdf)、[PowerShares 2016 年公告](https://www.nasdaqtrader.com/content/newsalerts/2016/infocircular/PowerShares%20Circular%20December%202016.pdf)、[Nasdaq 历史 ETF 清单](https://www.nasdaqtrader.com/content/newsalerts/2018/infocircular/Nasdaqlisted.html)。原 PDF 和提取文本一起归档。
4. 原 SP500 本地名称表；另外保存了当前 Nasdaq 名录作为候选参考，未将今日代码自动回填全部历史。
5. ANDV、TCF-C 的少数例外保留 SEC 原始链接、人工工具复核摘录和审核者 Codex；摘录不是伪造的原文下载。直接请求 SEC 返回 403 的情况也有记录。

Wikidata 批量接口因服务器负载未完成，未将缺失响应伪装成成功证据。不同来源的名字存在缩写、旧名与新名，均保留来源，不自动合并实体或批准别名。

## 查询与重建

在 `D:\finance\model\StockMixer+llm\StockMixer`，使用 stockmixer 环境：

```powershell
python scripts/22_build_security_catalog.py lookup --dataset NASDAQ --ticker AAON
python scripts/22_build_security_catalog.py lookup --dataset NYSE --ticker TCF-C
python scripts/22_build_security_catalog.py validate
```

查询会校验缓存文件、原身份表和股票轴；若被改动则报错，不静默返回错位名称。重新构建时从产物索引找到 `sources` 目录，执行：

```powershell
python scripts/22_build_security_catalog.py build --sources "产物目录\sources"
```

构建脚本只读取已缓存来源，不运行 Qwen、FinBERT、训练或上游采集；结果保存到新的 outputs 目录。新版本验证通过后再更新索引，旧版本仍保留。
