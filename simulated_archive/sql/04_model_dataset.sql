-- 04 建模数据集：有「浏览结果」行为的会话，一行一个会话
-- 用途：05_adjusted_logit.py 的观测性多变量调整（控制混杂），不作为漏斗口径的替代
-- 会话特征取首次检索（seq=1）的属性，与 02_funnel_by_segment.sql 的分群定义保持一致
WITH session_stage AS (
    SELECT
        session_id,
        MAX(CASE WHEN event_type = 'result_browse' THEN 1 ELSE 0 END) AS s3_browse,
        MAX(CASE WHEN event_type = 'doc_open'     THEN 1 ELSE 0 END) AS s4_open,
        MAX(CASE WHEN event_type = 'value_action' THEN 1 ELSE 0 END) AS s5_value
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
)
SELECT
    s.session_id,
    s.user_id,
    u.user_type,
    s.device,
    fq.query_type,
    fq.top1_relevance,
    fq.result_count,
    fq.latency_ms,
    ss.s4_open,
    ss.s5_value
FROM sessions s
JOIN users u          ON u.user_id = s.user_id
JOIN session_stage ss ON ss.session_id = s.session_id AND ss.s3_browse = 1
JOIN first_query fq   ON fq.session_id = s.session_id AND fq.rn = 1
ORDER BY s.session_id;