-- Paper Finder (PF) 会话级漏斗：一行一个检索会话（thread_id）
-- 队列：2025-06-03 ~ 2025-08-20（UTC）首次检索；2025-08-27 为数据截止，保证每会话有 >=7 天观察
-- 事件窗口：相对首次检索 = [-1 小时, +168 小时]（-1h 容忍服务时间戳前后小幅偏移；+7 天观察期）
-- 阶段：① 发起检索 → ② 展示 >=1 篇结果 → ③ 点击 >=1 篇 → ④ 点击 >=2 篇不同文献 → ⑤ 点击 >=3 篇不同文献
WITH first_query AS (
    SELECT thread_id, MIN(query_ts) AS qts, COUNT(*) AS n_queries
    FROM queries
    WHERE tool = 'pf'
    GROUP BY thread_id
),
cohort AS (
    SELECT thread_id, qts
    FROM first_query
    WHERE qts >= '2025-06-03 00:00:00'
      AND qts <= '2025-08-20 23:59:59.999999'
),
shown AS (
    SELECT s.thread_id,
           COUNT(*) AS n_shown,
           COUNT(DISTINCT s.corpus_id) AS n_shown_unique
    FROM pf_shown s
    JOIN cohort c ON c.thread_id = s.thread_id
    WHERE s.result_position < 999          -- 排除 21 行位置 999 的异常占位
    GROUP BY s.thread_id
),
clicks_valid AS (
    SELECT c.thread_id,
           COUNT(*) AS n_clicks,
           COUNT(DISTINCT c.corpus_id) AS n_docs
    FROM clicks c
    JOIN cohort co ON co.thread_id = c.thread_id
    WHERE c.tool = 'pf'
      AND (julianday(c.click_ts) - julianday(co.qts)) * 24.0 >= -1.0
      AND (julianday(c.click_ts) - julianday(co.qts)) * 24.0 <= 168.0
    GROUP BY c.thread_id
)
SELECT
    co.thread_id,
    co.qts,
    COALESCE(sh.n_shown, 0)        AS n_shown,
    COALESCE(sh.n_shown_unique, 0) AS n_shown_unique,
    COALESCE(cl.n_clicks, 0)       AS n_clicks,
    COALESCE(cl.n_docs, 0)         AS n_docs_clicked,
    1 AS s1_query,
    CASE WHEN COALESCE(sh.n_shown_unique, 0) >= 1 THEN 1 ELSE 0 END AS s2_shown,
    CASE WHEN COALESCE(sh.n_shown_unique, 0) >= 1 AND COALESCE(cl.n_docs, 0) >= 1 THEN 1 ELSE 0 END AS s3_click1,
    CASE WHEN COALESCE(sh.n_shown_unique, 0) >= 1 AND COALESCE(cl.n_docs, 0) >= 2 THEN 1 ELSE 0 END AS s4_click2,
    CASE WHEN COALESCE(sh.n_shown_unique, 0) >= 1 AND COALESCE(cl.n_docs, 0) >= 3 THEN 1 ELSE 0 END AS s5_click3
FROM cohort co
LEFT JOIN shown sh ON sh.thread_id = co.thread_id
LEFT JOIN clicks_valid cl ON cl.thread_id = co.thread_id;