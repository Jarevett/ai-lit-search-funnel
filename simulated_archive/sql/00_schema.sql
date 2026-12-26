-- 建表脚本（MySQL 8.0 / SQLite 均可执行）
DROP TABLE IF EXISTS events;
DROP TABLE IF EXISTS queries;
DROP TABLE IF EXISTS sessions;
DROP TABLE IF EXISTS users;

CREATE TABLE users (
    user_id      VARCHAR(16) PRIMARY KEY,
    user_type    VARCHAR(20) NOT NULL,
    signup_date  DATE        NOT NULL,
    field        VARCHAR(20) NOT NULL
);

CREATE TABLE sessions (
    session_id  VARCHAR(16) PRIMARY KEY,
    user_id     VARCHAR(16) NOT NULL,
    started_at  DATETIME    NOT NULL,
    device      VARCHAR(16) NOT NULL,
    channel     VARCHAR(20) NOT NULL
);

CREATE TABLE queries (
    query_id        VARCHAR(16) PRIMARY KEY,
    session_id      VARCHAR(16) NOT NULL,
    seq             INT         NOT NULL,
    submitted_at    DATETIME    NOT NULL,
    query_type      VARCHAR(24) NOT NULL,
    result_count    INT         NOT NULL,
    top1_relevance  DECIMAL(5,4) NOT NULL,
    latency_ms      INT         NOT NULL
);

CREATE TABLE events (
    event_id    VARCHAR(16) PRIMARY KEY,
    session_id  VARCHAR(16) NOT NULL,
    query_id    VARCHAR(16) NOT NULL,
    user_id     VARCHAR(16) NOT NULL,
    event_time  DATETIME    NOT NULL,
    event_type  VARCHAR(24) NOT NULL,
    doc_id      VARCHAR(16) NULL
);