-- Asta Interaction Dataset (allenai/asta-user-interactions) → SQLite 分析库
-- 由 scripts/01_build_db.py 执行；原始 Parquet 不提交 Git。
-- 所有时间列均存为 UTC 文本 'YYYY-MM-DD HH:MM:SS.ffffff'，便于与 SQLite julianday() 比较。

DROP TABLE IF EXISTS queries;
CREATE TABLE queries (
    thread_id TEXT NOT NULL,   -- 匿名化会话/报告 ID（跨表连接键）
    query     TEXT NOT NULL,   -- 用户原始检索词 / 问题
    query_ts  TEXT NOT NULL,   -- 提交时间（UTC）
    tool      TEXT NOT NULL    -- 'pf' = Paper Finder；'sqa' = ScholarQA
);

DROP TABLE IF EXISTS pf_shown;
CREATE TABLE pf_shown (
    thread_id       TEXT NOT NULL,
    result_position INTEGER NOT NULL,  -- 0-based 展示位置；999 为异常占位（21 行）
    corpus_id       INTEGER NOT NULL   -- Semantic Scholar 论文 ID
);

DROP TABLE IF EXISTS clicks;
CREATE TABLE clicks (
    thread_id TEXT NOT NULL,
    click_ts  TEXT NOT NULL,   -- 点击 Semantic Scholar 论文链接的时间（UTC）
    corpus_id INTEGER NOT NULL,
    tool      TEXT NOT NULL    -- 'pf' / 'sqa'
);

DROP TABLE IF EXISTS section_expansions;
CREATE TABLE section_expansions (
    thread_id  TEXT NOT NULL,
    expand_ts  TEXT NOT NULL,  -- 展开 ScholarQA 报告章节的时间（UTC）
    section_id INTEGER NOT NULL
);

DROP TABLE IF EXISTS report_sections;
CREATE TABLE report_sections (
    thread_id  TEXT NOT NULL,
    section_idx INTEGER NOT NULL  -- 报告章节编号；有行 = 报告生成成功
);

DROP TABLE IF EXISTS report_citations;
CREATE TABLE report_citations (
    thread_id TEXT NOT NULL,
    corpus_id INTEGER NOT NULL    -- 报告引用的论文
);