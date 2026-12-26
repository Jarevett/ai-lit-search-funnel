-- ScholarQA (SQA) 会话级漏斗：一行一个问题/报告（thread_id）
-- 队列同 PF：2025-06-03 ~ 2025-08-20（UTC），观察窗口 [-1h, +168h]
-- 说明：公开数据中所有 SQA 会话都已有报告章节表（生成覆盖率 100%），
--       因此不把「报告生成」列为流失步骤；第一步可观测分化是「是否展开章节」。
-- 阶段：① 提交问题 → ② 展开 >=1 个章节 → ③ 展开后点击 >=1 篇引用 → ④ 点击 >=2 篇不同引用
WITH first_query AS (
    SELECT thread_id, MIN(query_ts) AS qts
    FROM queries
    WHERE tool = 'sqa'
    GROUP BY thread_id
),
cohort AS (
    SELECT thread_id, qts
    FROM first_query
    WHERE qts >= '2025-06-03 00:00:00'
      AND qts <= '2025-08-20 23:59:59.999999'
),
sections AS (
    SELECT s.thread_id, COUNT(*) AS n_sections
    FROM report_sections s
    JOIN cohort c ON c.thread_id = s.thread_id
    GROUP BY s.thread_id
),
cited AS (
    SELECT rc.thread_id, COUNT(DISTINCT rc.corpus_id) AS n_cited_docs
    FROM report_citations rc
    JOIN cohort c ON c.thread_id = rc.thread_id
    GROUP BY rc.thread_id
),
expansions_valid AS (
    SELECT e.thread_id,
           COUNT(*) AS n_expand_events,
           COUNT(DISTINCT e.section_id) AS n_sections_expanded
    FROM section_expansions e
    JOIN cohort co ON co.thread_id = e.thread_id
    WHERE (julianday(e.expand_ts) - julianday(co.qts)) * 24.0 >= -1.0
      AND (julianday(e.expand_ts) - julianday(co.qts)) * 24.0 <= 168.0
    GROUP BY e.thread_id
),
clicks_valid AS (
    SELECT c.thread_id,
           COUNT(*) AS n_clicks,
           COUNT(DISTINCT c.corpus_id) AS n_docs
    FROM clicks c
    JOIN cohort co ON co.thread_id = c.thread_id
    WHERE c.tool = 'sqa'
      AND (julianday(c.click_ts) - julianday(co.qts)) * 24.0 >= -1.0
      AND (julianday(c.click_ts) - julianday(co.qts)) * 24.0 <= 168.0
    GROUP BY c.thread_id
)
SELECT
    co.thread_id,
    co.qts,
    COALESCE(s.n_sections, 0)               AS n_sections,
    COALESCE(cit.n_cited_docs, 0)           AS n_cited_docs,
    COALESCE(ex.n_expand_events, 0)         AS n_expand_events,
    COALESCE(ex.n_sections_expanded, 0)     AS n_sections_expanded,
    COALESCE(cl.n_clicks, 0)                AS n_clicks,
    COALESCE(cl.n_docs, 0)                  AS n_docs_clicked,
    1 AS s1_query,
    CASE WHEN COALESCE(ex.n_sections_expanded, 0) >= 1 THEN 1 ELSE 0 END AS s2_expand1,
    CASE WHEN COALESCE(ex.n_sections_expanded, 0) >= 1 AND COALESCE(cl.n_docs, 0) >= 1 THEN 1 ELSE 0 END AS s3_click1,
    CASE WHEN COALESCE(ex.n_sections_expanded, 0) >= 1 AND COALESCE(cl.n_docs, 0) >= 2 THEN 1 ELSE 0 END AS s4_click2
FROM cohort co
LEFT JOIN sections s ON s.thread_id = co.thread_id
LEFT JOIN cited cit ON cit.thread_id = co.thread_id
LEFT JOIN expansions_valid ex ON ex.thread_id = co.thread_id
LEFT JOIN clicks_valid cl ON cl.thread_id = co.thread_id;