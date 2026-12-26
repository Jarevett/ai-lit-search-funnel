# AI 文献检索漏斗分析

用 AI2 公开的 Asta Interaction Dataset，分析 PaperFinder 和 ScholarQA 两款科研工具里，用户在哪一步流失最多，并给出基于真实基线的 A/B 验证方案。

![PaperFinder 与 ScholarQA 双漏斗](figures/funnel_dropoff.png)

## 主要结论

- **PaperFinder**：最大流失在「展示结果 → 点击文献」。61,359 个看到结果的会话中，24,485 个点开了至少 1 篇，36,874 个（60.1%）没有点击。
- **ScholarQA**：最大流失在「展开章节 → 点击引用」。30,089 个展开章节的会话中，5,121 个点了至少 1 篇引用，24,968 个（83.0%）没有点击。
- **位置效应**：PaperFinder 第 1 位结果 CTR 为 20.5%，第 40 位之后只有 0.36%；前 10 位占 16.4% 曝光，贡献 65.3% 点击。
- **A/B 验证**：PaperFinder 展示后点击率基线 39.9%，目标提升 3pp 时每组约需 4,231 个会话，14 天实验可检出约 2.7pp。

两款工具最大的流失都发生在点击环节：用户已经看到了结果或展开了章节，但没有点开内容。

## 数据

本分析采用 AI2 公开发布的 **Asta Interaction Dataset**（Hugging Face: [allenai/asta-user-interactions](https://huggingface.co/datasets/allenai/asta-user-interactions)，ODC-BY 1.0）。数据来自 PaperFinder 和 ScholarQA 的用户交互日志，共 6 张表、1,399 万行：

| 表 | 行数 | 内容 |
|---|---:|---|
| `queries` | 259,038 | 用户查询、时间与工具标识（PaperFinder / ScholarQA） |
| `pf_shown` | 6,661,518 | PaperFinder 结果页展示的文献及位置 |
| `clicks` | 206,138 | 两个工具中 Semantic Scholar 链接点击 |
| `report_sections` | 761,733 | ScholarQA 报告章节 |
| `report_citations` | 5,878,418 | ScholarQA 报告引用的文献 |
| `section_expansions` | 225,921 | ScholarQA 章节展开事件 |

本次分析取 2025-06-03 至 2025-08-20 首次查询的 **127,119 个会话**（PaperFinder 69,736，ScholarQA 57,383），观察窗为首次查询前 1 小时到后 7 天。6 月 3 日起有完整的章节展开记录；8 月 20 日截止，保证每个会话至少有 7 天后续观察时间。

## 分析口径

- **PaperFinder 漏斗**：发起检索 → 展示至少 1 条结果 → 点击至少 1 篇 / 2 篇 / 3 篇不同文献。
- **ScholarQA 漏斗**：提交问题 → 展开至少 1 个报告章节 → 点击至少 1 篇 / 2 篇不同引用。所有 ScholarQA 会话都有报告章节，所以漏斗从「是否展开章节」开始。
- 转化率按相邻两步的会话数计算，并给出 Wilson 95% 置信区间。
- 点击指 Semantic Scholar 链接或报告引用链接点击，不等于下载全文。
- 位置 CTR 按「会话 × 文献」首次出现位置统计，只计能匹配到展示列表的点击。

## 结果

### 1. 最大流失：看到内容后没有点击

**PaperFinder（69,736 个会话）**

| 阶段 | 会话数 | 占起始 | 步内转化 | 步内流失 |
|---|---:|---:|---:|---:|
| 发起检索 | 69,736 | 100.0% | — | — |
| 展示 ≥1 篇结果 | 61,359 | 88.0% | 88.0% | 12.0% |
| 点击 ≥1 篇文献 | 24,485 | 35.1% | **39.9%** | **60.1%** |
| 点击 ≥2 篇文献 | 13,311 | 19.1% | 54.4% | 45.6% |
| 点击 ≥3 篇文献 | 8,812 | 12.6% | 66.2% | 33.8% |

**ScholarQA（57,383 个会话）**

| 阶段 | 会话数 | 占起始 | 步内转化 | 步内流失 |
|---|---:|---:|---:|---:|
| 提交问题 | 57,383 | 100.0% | — | — |
| 展开 ≥1 个章节 | 30,089 | 52.4% | 52.4% | 47.6% |
| 展开后点击 ≥1 篇引用 | 5,121 | 8.9% | **17.0%** | **83.0%** |
| 展开后点击 ≥2 篇引用 | 2,801 | 4.9% | 54.7% | 45.3% |

PaperFinder 每 100 个看到结果的会话，约有 40 个会点开至少 1 篇文献；ScholarQA 每 100 个展开章节的会话，只有约 17 个会点击引用。PaperFinder 另有约 12% 的检索没有展示结果，日志里无法区分是无结果、超时还是用户提前离开。

### 2. 结果位置：点击集中在最前面几条

![PaperFinder 位置 CTR](figures/pf_position_ctr.png)

在 3,544,557 次去重曝光中，第 1 位 CTR 为 20.50%，第 2 位 12.50%，第 3 位 9.23%，第 40 位以后只有 0.36%。前 10 位只占 16.4% 的曝光，却拿到 65.3% 的点击；第 40 位以后占 38.8% 曝光，只贡献 7.2% 点击。位置和文献相关性本身有关，不能把差异全部归因于排序。

### 3. 分群：问句式查询与报告长度

| 观察 | 对比 | 比例 | 差异 | Holm 校正 p |
|---|---|---|---:|---:|
| PaperFinder 展示后点击 | 含问号 vs 不含 | 34.1% vs 40.2% | −6.1pp | 2.1e-9 |
| ScholarQA 展开章节 | 含问号 vs 不含 | 36.6% vs 57.6% | −21.0pp | <1e-300 |
| ScholarQA 展开后点击引用 | 含问号 vs 不含 | 15.4% vs 17.3% | −1.9pp | 0.002 |
| ScholarQA 展开后点击引用 | 报告 1–5 节 vs 7–25 节 | 18.9% vs 14.0% | −4.9pp | 2.9e-18 |
| PaperFinder 展示后点击 | 查询 55–99 字 vs 1–31 字 | 42.2% vs 38.0% | +4.2pp | 2.5e-15（整体） |

问句式查询在 ScholarQA 中的章节展开率低了约 21pp，一种可能是用户直接在报告正文里看到了答案，不再展开细节；这只是待验证的产品假设。ScholarQA 报告越长，展开后引用点击率略有下降（18.9% → 14.0%）。完整分群和检验结果见 `data/out/real_segments.csv`。

### 4. 口径与局限

- 公开日志存在时间戳偏移：ScholarQA 有 24.4% 的章节展开事件早于首次查询，PaperFinder 有 0.91% 的点击早于首次查询，绝大多数在 1 小时内。因此观察窗放宽到查询前 1 小时；去掉这项容忍后，PaperFinder 展示后点击率从 39.90% 变为 39.74%，ScholarQA 展开后点击率从 17.02% 变为 17.95%，主要结论不变。
- 数据不含 `user_id`，无法计算留存或用户内相关系数（ICC）；A/B 样本量中用 ICC=0–0.10、人均 2.5 个会话做敏感性分析。
- PaperFinder 有 12.0% 的检索没有展示结果，可能是无结果、超时或提前离开；点击只代表链接点击，不代表阅读或满意。
- 分群和位置结果都是观察性差异，不能直接当作因果。

## 用 A/B 验证改进

优先验证 PaperFinder 的「展示 → 点击」，主指标为「展示至少 1 条结果后 7 日内点击至少 1 篇不同文献」。真实基线为 39.9%，日均约 777 个展示会话。取 α=0.05（双侧）、power=80%、50/50 分流：

| 工具 / 主指标 | 基线 | 日均暴露会话 | 目标 +3pp 时每组样本（ICC 0 / 0.10） | 100% 流量所需天数（ICC 0 / 0.10） |
|---|---:|---:|---:|---:|
| PaperFinder：展示后点击 ≥1 篇 | 39.9% | 776.7 | 4,231 / 4,866 | 10.9 / 12.5 天 |
| ScholarQA：展开后点击 ≥1 篇引用 | 17.0% | 380.9 | 2,631 / 3,026 | 13.8 / 15.9 天 |

- 做 14 天实验（100% 流量、50/50 分流）：PaperFinder 可检出约 2.64–2.84pp 的提升，ScholarQA 可检出约 2.98–3.20pp。
- 若只放开 50% 流量，所需天数约翻倍；最后一位用户入组后还要再等满 7 天观察。
- 护栏指标：未展示结果比例不上升（基线 12.0%）；点击深度不下降（PaperFinder 展示后点击 ≥2 篇占 21.7%，ScholarQA 展开后点击 ≥2 篇占 9.3%）；同时监控 p95 延迟、错误率和 Top10 相关性人工抽检。
- 完整样本量表见 `data/out/real_ab_power.csv` 和 `data/out/real_ab_plan_14d.csv`。

可以优先测试三个方向：

| 方向 | 改进假设 | 观察指标 |
|---|---|---|
| PaperFinder 结果列表 | 优化摘要可读性，加一句「为什么推荐」，对顶部结果做相关性重排 | 展示后点击 ≥1 篇 / ≥2 篇；无结果率、延迟 |
| ScholarQA 引用呈现 | 在报告摘要里直接放关键引用或悬浮预览，减少必须展开章节才能看到引用的步骤 | 展开后引用点击 ≥1 篇、引用点击深度 |
| 结果位置固化 | 前 10 位增加多样性或排序解释，测试点击能否更多分散到 4–10 位 | 4–10 位点击份额、点击深度、相关性抽检 |

## 复现

```bash
pip install -r requirements.txt
python scripts/00_download_asta.py   # 下载 6 个 Parquet 到 data/real/ 并校验 SHA-256
python scripts/01_build_db.py        # 构建本地 SQLite（约 2.8 GB）
python scripts/02_analyze.py         # 漏斗、位置 CTR、分群检验、敏感性分析
python scripts/03_make_chart.py      # 生成两张图
python scripts/04_ab_power.py        # 生成 A/B 样本量表
```

国内网络可切换 Hugging Face 镜像：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python scripts/00_download_asta.py
```

代码结构：

```text
scripts/   00_download_asta.py, 01_build_db.py, 02_analyze.py, 03_make_chart.py, 04_ab_power.py
sql/       00_schema.sql, 01_pf_thread_funnel.sql, 02_sqa_thread_funnel.sql, 03_pf_position_ctr.sql
data/out/  real_funnels.csv, real_position_ctr_bins.csv, real_segments.csv,
           real_sensitivity.csv, real_data_quality.csv, real_ab_power.csv, real_summary.json
figures/   funnel_dropoff.png, pf_position_ctr.png
```

原始 Parquet 约 630 MB、SQLite 约 2.8 GB，均不入 Git，运行脚本可重新生成。

## 数据引用

Allen Institute for AI (AI2). *Asta Interaction Dataset* [Data set]. Hugging Face. <https://huggingface.co/datasets/allenai/asta-user-interactions>（ODC-BY 1.0，访问日期 2026-12-26）。论文：Haddad et al. (2026), arXiv:2602.23335.