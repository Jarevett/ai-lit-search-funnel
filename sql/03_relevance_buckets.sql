-- 03 相关性分层：浏览结果后，Top1 相关度处于不同四分位的打开率
-- 目的是给「相关性/排序」这条改进假设提供描述性证据（相关不等于因果）
WITH session_stage AS (
    SELECT
        session_id,
        MAX(CASE WHEN event_type = 'result_browse' THEN 1 ELSE 0 END) AS s3_browse,
        MAX(CASE WHEN event_type = 'doc_open'     THEN 1 ELSE 0 END) AS s4_open
    FROM events
    GROUP BY session_id
),
first_query AS (
    SELECT
        session_id,
        top1_relevance,
        result_count,
        ROW_NUMBER() OVER (PARTITION BY session_id ORDER BY seq) AS rn
    FROM queries
),
browse AS (
    SELECT
        fq.top1_relevance,
        fq.result_count,
        ss.s4_open
    FROM session_stage ss
    JOIN first_query fq ON fq.session_id = ss.session_id AND fq.rn = 1
    WHERE ss.s3_browse = 1
      AND fq.result_count > 0
),
ranked AS (
    SELECT
        top1_relevance,
        s4_open,
        CUME_DIST() OVER (ORDER BY top1_relevance) AS cd
    FROM browse
),
bucketed AS (
    SELECT
        CASE
            WHEN cd <= 0.25 THEN 1
            WHEN cd <= 0.50 THEN 2
            WHEN cd <= 0.75 THEN 3
            ELSE 4
        END AS bucket_no,
        top1_relevance,
        s4_open
    FROM ranked
)
SELECT
    bucket_no,
    CASE bucket_no
        WHEN 1 THEN 'Q1 相关性最低 25%'
        WHEN 2 THEN 'Q2'
        WHEN 3 THEN 'Q3'
        ELSE 'Q4 相关性最高 25%'
    END AS relevance_bucket,
    COUNT(*) AS sessions_browsed,
    ROUND(AVG(top1_relevance), 3) AS avg_top1_relevance,
    SUM(s4_open) AS sessions_opened,
    ROUND(100.0 * SUM(s4_open) / COUNT(*), 2) AS open_rate_pct
FROM bucketed
GROUP BY bucket_no
ORDER BY bucket_no;