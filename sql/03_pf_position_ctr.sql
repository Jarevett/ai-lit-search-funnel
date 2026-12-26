-- Paper Finder 结果位置 CTR：曝光级（thread_id × 展示文献）
-- 曝光：去重后的 (thread_id, corpus_id)，位置取首次出现位置；位置 999 占位排除
-- 点击：窗口内命中同一 (thread_id, corpus_id) 的 Semantic Scholar 链接点击（去重）
-- 只统计能匹配到展示列表的点击；无法匹配的点击仍计入漏斗的「点击」阶段，但不进入位置 CTR
WITH first_query AS (
    SELECT thread_id, MIN(query_ts) AS qts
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
    SELECT s.thread_id, s.corpus_id, MIN(s.result_position) AS pos
    FROM pf_shown s
    JOIN cohort c ON c.thread_id = s.thread_id
    WHERE s.result_position < 999
    GROUP BY s.thread_id, s.corpus_id
),
valid_clicks AS (
    SELECT DISTINCT c.thread_id, c.corpus_id
    FROM clicks c
    JOIN cohort co ON co.thread_id = c.thread_id
    WHERE c.tool = 'pf'
      AND (julianday(c.click_ts) - julianday(co.qts)) * 24.0 >= -1.0
      AND (julianday(c.click_ts) - julianday(co.qts)) * 24.0 <= 168.0
),
joined AS (
    SELECT sh.pos,
           CASE WHEN vc.thread_id IS NOT NULL THEN 1 ELSE 0 END AS clicked
    FROM shown sh
    LEFT JOIN valid_clicks vc
      ON vc.thread_id = sh.thread_id AND vc.corpus_id = sh.corpus_id
)
SELECT pos AS result_position,
       COUNT(*) AS impressions,
       SUM(clicked) AS clicks
FROM joined
GROUP BY pos
ORDER BY pos;