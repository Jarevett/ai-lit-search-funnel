-- 01 整体漏斗：会话级 5 步，计算每步转化率、流失率与绝对流失人数
-- 口径：一个会话只要触发过某类事件，即算到达该步；不要求事件严格相邻。
WITH session_stage AS (
    SELECT
        session_id,
        MAX(CASE WHEN event_type = 'query_submit'     THEN 1 ELSE 0 END) AS s1_submit,
        MAX(CASE WHEN event_type = 'results_rendered' THEN 1 ELSE 0 END) AS s2_results,
        MAX(CASE WHEN event_type = 'result_browse'    THEN 1 ELSE 0 END) AS s3_browse,
        MAX(CASE WHEN event_type = 'doc_open'         THEN 1 ELSE 0 END) AS s4_open,
        MAX(CASE WHEN event_type = 'value_action'     THEN 1 ELSE 0 END) AS s5_value
    FROM events
    GROUP BY session_id
),
stage_counts AS (
    SELECT 1 AS step_no, '发起检索' AS step_name, 'query_submit'     AS event_type, COUNT(*) AS sessions FROM session_stage WHERE s1_submit  = 1
    UNION ALL
    SELECT 2, '获得结果', 'results_rendered', COUNT(*) FROM session_stage WHERE s2_results = 1
    UNION ALL
    SELECT 3, '浏览结果', 'result_browse',    COUNT(*) FROM session_stage WHERE s3_browse  = 1
    UNION ALL
    SELECT 4, '打开文献', 'doc_open',         COUNT(*) FROM session_stage WHERE s4_open    = 1
    UNION ALL
    SELECT 5, '有效动作', 'value_action',     COUNT(*) FROM session_stage WHERE s5_value   = 1
),
with_prev AS (
    SELECT
        step_no,
        step_name,
        event_type,
        sessions,
        LAG(sessions)       OVER (ORDER BY step_no) AS prev_sessions,
        FIRST_VALUE(sessions) OVER (ORDER BY step_no) AS total_sessions
    FROM stage_counts
)
SELECT
    step_no,
    step_name,
    event_type,
    sessions,
    prev_sessions,
    prev_sessions - sessions AS drop_sessions,
    ROUND(100.0 * sessions / total_sessions, 2) AS overall_conversion_pct,
    CASE WHEN prev_sessions IS NULL THEN NULL
         ELSE ROUND(100.0 * sessions / prev_sessions, 2) END AS step_conversion_pct,
    CASE WHEN prev_sessions IS NULL THEN NULL
         ELSE ROUND(100.0 * (prev_sessions - sessions) / prev_sessions, 2) END AS step_drop_pct,
    CASE WHEN prev_sessions IS NULL THEN NULL
         ELSE ROUND(100.0 * (prev_sessions - sessions) / total_sessions, 2) END AS drop_pp_of_total
FROM with_prev
ORDER BY step_no;