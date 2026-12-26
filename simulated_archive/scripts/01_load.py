# -*- coding: utf-8 -*-
"""把 data/raw/*.csv 装载进数据库。

默认使用 SQLite（零配置，推荐）：data/lit_search.sqlite
    python scripts/01_load.py

也可以装载到本机 MySQL 8.0：
    python scripts/01_load.py --engine mysql
环境变量（均可选）：
    LIT_DB_HOST=127.0.0.1  LIT_DB_PORT=3306  LIT_DB_USER=root
    LIT_DB_PASSWORD=******  LIT_DB_NAME=lit_search
"""
from __future__ import annotations

import argparse
import os
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SCHEMA = ROOT / "sql" / "00_schema.sql"
TABLES = ["users", "sessions", "queries", "events"]
INDEXES = [
    "CREATE INDEX idx_events_session ON events (session_id)",
    "CREATE INDEX idx_events_type ON events (event_type)",
    "CREATE INDEX idx_queries_session ON queries (session_id)",
]


def clean_rows(df: pd.DataFrame) -> list[list]:
    """把 NaN 转成 None，并转成 Python 原生类型（pymysql 不接受 numpy 标量）。"""
    rows = []
    for tup in df.itertuples(index=False, name=None):
        r = []
        for v in tup:
            if pd.isna(v):
                r.append(None)
            elif hasattr(v, "item"):
                r.append(v.item())
            else:
                r.append(v)
        rows.append(r)
    return rows


def load_sqlite(db_path: Path) -> None:
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA.read_text(encoding="utf-8"))
    for t in TABLES:
        df = pd.read_csv(RAW / f"{t}.csv")
        ph = ",".join(["?"] * len(df.columns))
        con.executemany(f"INSERT INTO {t} VALUES ({ph})", clean_rows(df))
        print(f"  loaded {t}: {len(df):,} rows")
    for stmt in INDEXES:
        con.execute(stmt)
    con.commit()
    con.close()
    print(f"SQLite ready -> {db_path}")


def load_mysql() -> None:
    import pymysql

    cfg = dict(
        host=os.environ.get("LIT_DB_HOST", "127.0.0.1"),
        port=int(os.environ.get("LIT_DB_PORT", "3306")),
        user=os.environ.get("LIT_DB_USER", "root"),
        password=os.environ.get("LIT_DB_PASSWORD", ""),
        charset="utf8mb4",
    )
    db_name = os.environ.get("LIT_DB_NAME", "lit_search")
    conn = pymysql.connect(**cfg)
    with conn.cursor() as cur:
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{db_name}` DEFAULT CHARACTER SET utf8mb4")
        cur.execute(f"USE `{db_name}`")
        raw_sql = "\n".join(
            line for line in SCHEMA.read_text(encoding="utf-8").splitlines()
            if not line.strip().startswith("--")
        )
        for stmt in [s.strip() for s in raw_sql.split(";") if s.strip()]:
            cur.execute(stmt)
        for t in TABLES:
            df = pd.read_csv(RAW / f"{t}.csv")
            ph = ",".join(["%s"] * len(df.columns))
            cur.executemany(f"INSERT INTO {t} VALUES ({ph})", clean_rows(df))
            print(f"  loaded {t}: {len(df):,} rows")
        for stmt in INDEXES:
            try:
                cur.execute(stmt)
            except Exception as e:  # 索引已存在等
                print("  index skipped:", e)
        conn.commit()
        cur.execute("SELECT COUNT(*) FROM events")
        print("  events count in MySQL:", cur.fetchone()[0])
    conn.close()
    print(f"MySQL ready -> {cfg['host']}:{cfg['port']}/{db_name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["sqlite", "mysql"], default="sqlite")
    ap.add_argument("--db", default=str(ROOT / "data" / "lit_search.sqlite"))
    args = ap.parse_args()
    if args.engine == "sqlite":
        load_sqlite(Path(args.db))
    else:
        load_mysql()


if __name__ == "__main__":
    main()