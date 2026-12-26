-- 02 分群漏斗：按「首次检索类型」「设备」「用户类型」拆解 5 步漏斗
-- 说明：一个会话可能有多次重搜，这里用首次检索的类型代表该会话（ROW_NUMBER 取 seq 最小的一条）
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
first_query AS (
    SELECT
        session_id,
        query_type,
        top1_relevance,
        result_count,
        latency_ms,
        ROW_NUMBER() OVER (PARTITION BY session_id ORDER BY seq) AS rn
    FROM queries
),
session_wide AS (
    SELECT
        s.session_id,
        s.device,
        u.user_type,
        fq.query_type,
        fq.top1_relevance,
        fq.result_count,
        ss.s1_submit,
        ss.s2_results,
        ss.s3_browse,
        ss.s4_open,
        ss.s5_value
    FROM sessions s
    JOIN users u         ON u.user_id = s.user_id
    JOIN session_stage ss ON ss.session_id = s.session_id
    JOIN first_query fq   ON fq.session_id = s.session_id AND fq.rn = 1
)
SELECT
    'query_type' AS dimension,
    query_type   AS segment,
    COUNT(*)     AS sessions,
    SUM(s1_submit) AS s1_submit,
    SUM(s2_results) AS s2_results,
    SUM(s3_browse) AS s3_browse,
    SUM(s4_open) AS s4_open,
    SUM(s5_value) AS s5_value
FROM session_wide
GROUP BY query_type

UNION ALL

SELECT
    'device' AS dimension,
    device   AS segment,
    COUNT(*) AS sessions,
    SUM(s1_submit), SUM(s2_results), SUM(s3_browse), SUM(s4_open), SUM(s5_value)
FROM session_wide
GROUP BY device

UNION ALL

SELECT
    'user_type' AS dimension,
    user_type   AS segment,
    COUNT(*) AS sessions,
    SUM(s1_submit), SUM(s2_results), SUM(s3_browse), SUM(s4_open), SUM(s5_value)
FROM session_wide
GROUP BY user_type

ORDER BY dimension, sessions DESC;