# -*- coding: utf-8 -*-
"""把 Asta 真实交互数据集的 6 个 Parquet 文件装载为本地 SQLite 分析库。

输入：data/real/*.parquet（由 00_download_asta.py 下载，原始文件不入 Git）
输出：data/asta_real.sqlite（约 2.8GB，同样不入 Git）
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "real"
DB = ROOT / "data" / "asta_real.sqlite"
SCHEMA = ROOT / "sql" / "00_schema.sql"


def ts_to_text(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True).dt.strftime("%Y-%m-%d %H:%M:%S.%f")


def main() -> None:
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA cache_size=-200000")
    con.executescript(SCHEMA.read_text(encoding="utf-8"))

    t0 = time.time()
    jobs = [
        ("queries", "optin_queries_anonymized.parquet",
         ["thread_id", "query", "query_ts", "tool"],
         ["thread_id", "query", "query_ts", "tool"]),
        ("pf_shown", "pf_shown_results_anonymized.parquet",
         ["thread_id", "result_position", "corpus_id"],
         ["thread_id", "result_position", "corpus_id"]),
        ("clicks", "s2_link_clicks_anonymized.parquet",
         ["thread_id", "s2_link_click_ts", "corpus_id", "tool"],
         ["thread_id", "click_ts", "corpus_id", "tool"]),
        ("section_expansions", "section_expansions_anonymized.parquet",
         ["thread_id", "section_expand_ts", "section_id"],
         ["thread_id", "expand_ts", "section_id"]),
        ("report_sections", "report_section_titles_anonymized.parquet",
         ["thread_id", "section_idx"],
         ["thread_id", "section_idx"]),
        ("report_citations", "report_corpus_ids_anonymized.parquet",
         ["thread_id", "corpus_id"],
         ["thread_id", "corpus_id"]),
    ]
    counts = {}
    for table, parquet, cols, select in jobs:
        # select 列名若与表列名不同，列来源仍从 parquet 的 cols 读取
        pf = pq.ParquetFile(RAW / parquet)
        sql = f"INSERT INTO {table} VALUES ({','.join('?' * len(select))})"
        total = 0
        con.execute("BEGIN")
        for batch in pf.iter_batches(batch_size=200_000, columns=cols):
            df = batch.to_pandas()
            vals = []
            for src, dst in zip(cols, select):
                s = df[src]
                if dst in ("query_ts", "click_ts", "expand_ts"):
                    s = ts_to_text(s)
                vals.append(s.tolist())
            con.executemany(sql, zip(*vals))
            total += len(df)
        con.execute("COMMIT")
        counts[table] = total
        print(f"  loaded {table:<18} {total:>9,} rows  ({time.time()-t0:.1f}s)")

    print("creating indexes ...")
    idx = [
        ("idx_queries_thread", "queries(thread_id)"),
        ("idx_clicks_thread", "clicks(thread_id)"),
        ("idx_clicks_thread_corpus", "clicks(thread_id, corpus_id)"),
        ("idx_exp_thread", "section_expansions(thread_id)"),
        ("idx_sections_thread", "report_sections(thread_id)"),
        ("idx_citations_thread", "report_citations(thread_id)"),
        ("idx_shown_thread", "pf_shown(thread_id)"),
        ("idx_shown_thread_corpus", "pf_shown(thread_id, corpus_id)"),
    ]
    for name, target in idx:
        con.execute(f"CREATE INDEX {name} ON {target}")
    con.execute("ANALYZE")
    con.commit()
    con.close()

    print(f"\nDB: {DB}")
    print(f"size: {DB.stat().st_size/1e6:.1f} MB | total rows: {sum(counts.values()):,} | {time.time()-t0:.1f}s")
    print("counts:", counts)


if __name__ == "__main__":
    main()