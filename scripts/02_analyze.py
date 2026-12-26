# -*- coding: utf-8 -*-
"""真实 Asta 公开日志分析：漏斗、位置 CTR、分群检验、数据质量与敏感性分析。

输入：data/asta_real.sqlite（由 scripts/01_build_db.py 生成）与 sql/*.sql
输出：data/out/real_*.csv / real_summary.json
运行：
    python scripts/02_analyze.py
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "asta_real.sqlite"
SQL_DIR = ROOT / "sql"
OUT_DIR = ROOT / "data" / "out"

COHORT_START = "2025-06-03 00:00:00"
COHORT_END = "2025-08-20 23:59:59.999999"
COHORT_DAYS = 79
Z = norm.ppf(0.975)

# 事件窗口变体（小时，相对首次查询）
WINDOWS = {
    "base_-1h_to_7d": (-1.0, 168.0),
    "strict_0_to_7d": (0.0, 168.0),
    "short_-1h_to_24h": (-1.0, 24.0),
    "short_-1h_to_1h": (-1.0, 1.0),
}


# ---------------------------------------------------------------------------
# 统计工具
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = Z) -> tuple[float, float]:
    """二项比例的 Wilson 95% 置信区间（返回小数 0~1）。"""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def two_prop_z(k1: int, n1: int, k0: int, n0: int) -> dict:
    """两个独立比例的 z 检验；返回 diff(pp)、CI、z、双侧 p。"""
    p1, p0 = k1 / n1, k0 / n0
    diff = p1 - p0
    se = math.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    z = diff / se if se > 0 else float("nan")
    p = 2.0 * norm.sf(abs(z)) if se > 0 else float("nan")
    return {
        "diff_pp": diff * 100.0,
        "diff_ci_low_pp": (diff - Z * se) * 100.0,
        "diff_ci_high_pp": (diff + Z * se) * 100.0,
        "stat": z,
        "p_value": p,
    }


def chi_square_groups(events: list[int], ns: list[int]) -> tuple[float, float]:
    table = np.array([events, [n - e for n, e in zip(ns, events)]], dtype=float)
    stat, p, _, _ = chi2_contingency(table, correction=False)
    return stat, p


def holm_adjust(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni 校正（忽略 NaN）。"""
    out = [float("nan")] * len(pvals)
    valid = [(i, p) for i, p in enumerate(pvals) if pd.notna(p)]
    valid.sort(key=lambda x: x[1])
    m = len(valid)
    running = 0.0
    for rank, (idx, p) in enumerate(valid):
        adj = min(1.0, max(running, (m - rank) * p))
        running = adj
        out[idx] = adj
    return out


# ---------------------------------------------------------------------------
# 读取数据
# ---------------------------------------------------------------------------
def load_data(con: sqlite3.Connection):
    pf = pd.read_sql_query((SQL_DIR / "01_pf_thread_funnel.sql").read_text(encoding="utf-8"), con)
    sqa = pd.read_sql_query((SQL_DIR / "02_sqa_thread_funnel.sql").read_text(encoding="utf-8"), con)
    pos = pd.read_sql_query((SQL_DIR / "03_pf_position_ctr.sql").read_text(encoding="utf-8"), con)
    q = pd.read_sql_query("SELECT thread_id, query, tool FROM queries", con)
    q = q.sort_values("thread_id").drop_duplicates("thread_id")
    pf = pf.merge(q[["thread_id", "query"]], on="thread_id", how="left")
    sqa = sqa.merge(q[["thread_id", "query"]], on="thread_id", how="left")
    for df in (pf, sqa):
        s = df["query"].fillna("")
        df["chars"] = s.str.len()
        df["cjk"] = s.map(lambda x: any("\u4e00" <= ch <= "\u9fff" for ch in x))
        df["question"] = s.str.contains(r"\?|？", regex=True)
    return pf, sqa, pos


# ---------------------------------------------------------------------------
# 漏斗表
# ---------------------------------------------------------------------------
def build_funnels(pf: pd.DataFrame, sqa: pd.DataFrame) -> pd.DataFrame:
    specs = [
        (
            "PF",
            "PaperFinder（论文检索）",
            [
                ("s1_query", "① 发起检索"),
                ("s2_shown", "② 展示 ≥1 篇结果"),
                ("s3_click1", "③ 点击 ≥1 篇文献"),
                ("s4_click2", "④ 点击 ≥2 篇文献"),
                ("s5_click3", "⑤ 点击 ≥3 篇文献"),
            ],
            pf,
        ),
        (
            "SQA",
            "ScholarQA（引用问答）",
            [
                ("s1_query", "① 提交问题"),
                ("s2_expand1", "② 展开 ≥1 个报告章节"),
                ("s3_click1", "③ 展开后点击 ≥1 篇引用"),
                ("s4_click2", "④ 展开后点击 ≥2 篇引用"),
            ],
            sqa,
        ),
    ]
    rows = []
    for tool, tool_name, steps, df in specs:
        n0 = int(df[steps[0][0]].sum())
        prev_n = None
        for i, (col, label) in enumerate(steps, start=1):
            n = int(df[col].sum())
            share = n / n0
            share_lo, share_hi = wilson_ci(n, n0)
            if prev_n is None:
                conv = lo = hi = drop = drop_lo = drop_hi = float("nan")
                lost = 0
                step_type = "start"
            else:
                conv = n / prev_n
                lo, hi = wilson_ci(n, prev_n)
                drop = 1.0 - conv
                drop_lo, drop_hi = 1.0 - hi, 1.0 - lo
                lost = prev_n - n
                step_type = "step"
            rows.append(
                {
                    "tool": tool,
                    "tool_name": tool_name,
                    "step_order": i,
                    "step_key": col,
                    "step_name": label,
                    "n_threads": n,
                    "share_of_start_pct": round(share * 100, 2),
                    "share_ci_low_pct": round(share_lo * 100, 2),
                    "share_ci_high_pct": round(share_hi * 100, 2),
                    "prev_n_threads": prev_n if prev_n is not None else n,
                    "step_type": step_type,
                    "lost_from_prev": lost,
                    "step_conversion_pct": round(conv * 100, 2) if pd.notna(conv) else "",
                    "step_conversion_ci_low_pct": round(lo * 100, 2) if pd.notna(lo) else "",
                    "step_conversion_ci_high_pct": round(hi * 100, 2) if pd.notna(hi) else "",
                    "step_drop_pct": round(drop * 100, 2) if pd.notna(drop) else "",
                    "step_drop_ci_low_pct": round(drop_lo * 100, 2) if pd.notna(drop_lo) else "",
                    "step_drop_ci_high_pct": round(drop_hi * 100, 2) if pd.notna(drop_hi) else "",
                }
            )
            prev_n = n
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 位置 CTR
# ---------------------------------------------------------------------------
def build_position_tables(pos: pd.DataFrame):
    exact = pos.sort_values("result_position").copy()
    exact["ctr_pct"] = exact["clicks"] / exact["impressions"] * 100
    ci = exact.apply(lambda r: wilson_ci(int(r["clicks"]), int(r["impressions"])), axis=1)
    exact["ctr_ci_low_pct"] = [round(a * 100, 2) for a, _ in ci]
    exact["ctr_ci_high_pct"] = [round(b * 100, 2) for _, b in ci]
    exact = exact[
        ["result_position", "impressions", "clicks", "ctr_pct", "ctr_ci_low_pct", "ctr_ci_high_pct"]
    ].round({"ctr_pct": 3})

    bins = [
        (0, 0, "0（第 1 位）"),
        (1, 1, "1"),
        (2, 2, "2"),
        (3, 4, "3–4"),
        (5, 9, "5–9"),
        (10, 19, "10–19"),
        (20, 39, "20–39"),
        (40, 10_000, "40+"),
    ]
    rows = []
    tot_imp, tot_clk = int(pos["impressions"].sum()), int(pos["clicks"].sum())
    for order, (lo, hi, label) in enumerate(bins, start=1):
        sub = pos[(pos["result_position"] >= lo) & (pos["result_position"] <= hi)]
        imp, clk = int(sub["impressions"].sum()), int(sub["clicks"].sum())
        c_lo, c_hi = wilson_ci(clk, imp)
        rows.append(
            {
                "bin_order": order,
                "position_bin": label,
                "pos_min": lo,
                "pos_max": hi if hi < 10_000 else int(exact["result_position"].max()),
                "n_positions": int(len(sub)),
                "impressions": imp,
                "clicks": clk,
                "ctr_pct": round(clk / imp * 100, 2),
                "ctr_ci_low_pct": round(c_lo * 100, 2),
                "ctr_ci_high_pct": round(c_hi * 100, 2),
                "impression_share_pct": round(imp / tot_imp * 100, 1),
                "click_share_pct": round(clk / tot_clk * 100, 1),
            }
        )
    return exact, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 分群与显著性检验
# ---------------------------------------------------------------------------
def _quartile_rows(df: pd.DataFrame, dim: str, outcome: str, tool: str, population: str):
    sub = df.dropna(subset=[dim, outcome]).copy()
    # 使用 4 分位，边界重复时自动合并（SQA n_sections 中位附近有并列值）
    sub["_grp"] = pd.qcut(sub[dim], q=4, duplicates="drop")
    grouped = sub.groupby("_grp", observed=True)
    rows = []
    events, ns = [], []
    for i, (_, g) in enumerate(grouped, start=1):
        lo, hi = int(g[dim].min()), int(g[dim].max())
        n = len(g)
        e = int(g[outcome].sum())
        ci_lo, ci_hi = wilson_ci(e, n)
        events.append(e)
        ns.append(n)
        unit = {"chars": " 字符", "n_shown_unique": " 条", "n_sections": " 节"}.get(dim, "")
        seg = f"{lo}{unit}" if lo == hi else f"{lo}–{hi}{unit}"
        rows.append(
            {
                "tool": tool,
                "population": population,
                "outcome": outcome,
                "dimension": dim,
                "segment": f"Q{i}：{seg}",
                "n": n,
                "events": e,
                "rate_pct": round(e / n * 100, 2),
                "ci_low_pct": round(ci_lo * 100, 2),
                "ci_high_pct": round(ci_hi * 100, 2),
                "ref_segment": "",
                "diff_vs_ref_pp": float("nan"),
                "diff_ci_low_pp": float("nan"),
                "diff_ci_high_pp": float("nan"),
                "stat": float("nan"),
                "p_value": float("nan"),
                "test": f"chi-square（{len(grouped)} 组）",
            }
        )
    stat, p = chi_square_groups(events, ns)
    for r in rows:
        r["stat"] = round(stat, 2)
        r["p_value"] = p
    return rows


def _binary_rows(df: pd.DataFrame, dim: str, outcome: str, tool: str, population: str):
    rows = []
    ref_mask = ~df[dim].astype(bool)
    test_mask = df[dim].astype(bool)
    n0, e0 = int(ref_mask.sum()), int(df.loc[ref_mask, outcome].sum())
    n1, e1 = int(test_mask.sum()), int(df.loc[test_mask, outcome].sum())
    for label, mask, n, e, ref in [("否", ref_mask, n0, e0, ""), ("是", test_mask, n1, e1, "否")]:
        lo, hi = wilson_ci(e, n)
        row = {
            "tool": tool,
            "population": population,
            "outcome": outcome,
            "dimension": dim,
            "segment": label,
            "n": n,
            "events": e,
            "rate_pct": round(e / n * 100, 2),
            "ci_low_pct": round(lo * 100, 2),
            "ci_high_pct": round(hi * 100, 2),
            "ref_segment": ref,
            "diff_vs_ref_pp": float("nan"),
            "diff_ci_low_pp": float("nan"),
            "diff_ci_high_pp": float("nan"),
            "stat": float("nan"),
            "p_value": float("nan"),
            "test": "",
        }
        if label == "是":
            res = two_prop_z(e1, n1, e0, n0)
            row.update(
                {
                    "diff_vs_ref_pp": round(res["diff_pp"], 2),
                    "diff_ci_low_pp": round(res["diff_ci_low_pp"], 2),
                    "diff_ci_high_pp": round(res["diff_ci_high_pp"], 2),
                    "stat": round(res["stat"], 2),
                    "p_value": res["p_value"],
                    "test": "two-proportion z（vs 否）",
                }
            )
        rows.append(row)
    return rows


def build_segments(pf: pd.DataFrame, sqa: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # PF：展示结果后是否点击 >=1 篇（主转化指标）
    shown = pf[pf["s2_shown"] == 1]
    for dim in ("chars", "n_shown_unique"):
        rows += _quartile_rows(shown, dim, "s3_click1", "PF", "PF 展示 ≥1 条结果")
    for dim in ("question", "cjk"):
        rows += _binary_rows(shown, dim, "s3_click1", "PF", "PF 展示 ≥1 条结果")
    # SQA：是否展开章节（全部会话）
    for dim in ("chars", "question", "cjk"):
        if dim == "chars":
            rows += _quartile_rows(sqa, dim, "s2_expand1", "SQA", "SQA 全部会话（报告已生成）")
        else:
            rows += _binary_rows(sqa, dim, "s2_expand1", "SQA", "SQA 全部会话（报告已生成）")
    # SQA：展开后是否点击引用
    exp = sqa[sqa["s2_expand1"] == 1]
    for dim in ("question", "cjk"):
        rows += _binary_rows(exp, dim, "s3_click1", "SQA", "SQA 已展开 ≥1 个章节")
    rows += _quartile_rows(exp, "n_sections", "s3_click1", "SQA", "SQA 已展开 ≥1 个章节")

    df = pd.DataFrame(rows)
    # 对所有可检验的主检验做 Holm 校正（仅 p_value 非空的行）
    mask = df["p_value"].notna()
    adjusted = holm_adjust(df.loc[mask, "p_value"].tolist())
    df.loc[mask, "p_holm"] = adjusted
    return df


# ---------------------------------------------------------------------------
# 敏感性分析 & 数据质量
# ---------------------------------------------------------------------------
def _first_query_clicks(con: sqlite3.Connection, tool: str) -> pd.DataFrame:
    q = """
    WITH fq AS (
        SELECT thread_id, MIN(query_ts) AS qts
        FROM queries WHERE tool = ? GROUP BY thread_id
    )
    SELECT c.thread_id, fq.qts, c.click_ts, c.corpus_id
    FROM clicks c JOIN fq ON fq.thread_id = c.thread_id
    WHERE c.tool = ?
      AND fq.qts >= ? AND fq.qts <= ?
    """
    return pd.read_sql_query(q, con, params=[tool, tool, COHORT_START, COHORT_END])


def _first_query_expansions(con: sqlite3.Connection) -> pd.DataFrame:
    q = """
    WITH fq AS (
        SELECT thread_id, MIN(query_ts) AS qts
        FROM queries WHERE tool = 'sqa' GROUP BY thread_id
    )
    SELECT e.thread_id, fq.qts, e.expand_ts, e.section_id
    FROM section_expansions e JOIN fq ON fq.thread_id = e.thread_id
    WHERE fq.qts >= ? AND fq.qts <= ?
    """
    return pd.read_sql_query(q, con, params=[COHORT_START, COHORT_END])


def _distinct_in_window(events: pd.DataFrame, ids: pd.DataFrame, key: str, lo: float, hi: float) -> pd.Series:
    """每个 thread 在 [lo, hi] 小时窗口内去重 key 的数量（Series 索引 thread_id）。"""
    if events.empty:
        return pd.Series(dtype=int)
    dt_h = (pd.to_datetime(events["event_ts"]) - pd.to_datetime(events["qts"])).dt.total_seconds() / 3600.0
    ok = events[(dt_h >= lo) & (dt_h <= hi)]
    counts = ok.groupby("thread_id")[key].nunique()
    return counts.reindex(ids["thread_id"]).fillna(0).astype(int)


def build_sensitivity(pf: pd.DataFrame, sqa: pd.DataFrame, con: sqlite3.Connection) -> pd.DataFrame:
    pf_clicks = _first_query_clicks(con, "pf").rename(columns={"click_ts": "event_ts"})
    sqa_clicks = _first_query_clicks(con, "sqa").rename(columns={"click_ts": "event_ts"})
    sqa_exp = _first_query_expansions(con)
    sqa_exp = sqa_exp.rename(columns={"expand_ts": "event_ts"})

    rows = []
    for name, (lo, hi) in WINDOWS.items():
        window_label = f"[{lo:g}h, +{hi:g}h]"
        # ---------- PF ----------
        if name == "base_-1h_to_7d":
            shown_mask = pf["s2_shown"] == 1
            n_shown = int(shown_mask.sum())
            c1 = int(pf.loc[shown_mask, "s3_click1"].sum())
            c2 = int(pf.loc[shown_mask, "s4_click2"].sum())
            c3 = int(pf.loc[shown_mask, "s5_click3"].sum())
        else:
            docs = _distinct_in_window(pf_clicks, pf, "corpus_id", lo, hi)
            pf2 = pd.DataFrame({"thread_id": pf["thread_id"], "shown": pf["s2_shown"], "docs": docs.values})
            sh = pf2[pf2["shown"] == 1]
            n_shown = int(len(sh))
            c1, c2, c3 = int((sh["docs"] >= 1).sum()), int((sh["docs"] >= 2).sum()), int((sh["docs"] >= 3).sum())
        n_pf = len(pf)
        notes = {
            "base_-1h_to_7d": "主口径：容忍 1 小时时钟偏移 + 7 天观察期",
            "strict_0_to_7d": "严格顺序：不允许早于查询的点击/展开",
            "short_-1h_to_24h": "24 小时观察窗口（首日转化）",
            "short_-1h_to_1h": "1 小时观察窗口（即时转化）",
        }[name]
        rows.append(
            {
                "variant": name,
                "window": window_label,
                "tool": "PF",
                "n_cohort_threads": n_pf,
                "n_content_threads": n_shown,
                "content_rate_pct": round(n_shown / n_pf * 100, 2),
                "n_click1_given_content": c1,
                "click1_given_content_pct": round(c1 / n_shown * 100, 2) if n_shown else np.nan,
                "n_click2_given_content": c2,
                "click2_given_content_pct": round(c2 / n_shown * 100, 2) if n_shown else np.nan,
                "n_click3_given_content": c3,
                "click3_given_content_pct": round(c3 / n_shown * 100, 2) if n_shown else np.nan,
                "click1_unconditional_pct": round(c1 / n_pf * 100, 2),
                "note": notes,
            }
        )

        # ---------- SQA ----------
        if name == "base_-1h_to_7d":
            n_all = len(sqa)
            n_exp = int(sqa["s2_expand1"].sum())
            e1 = int(sqa["s3_click1"].sum())
            e2 = int(sqa["s4_click2"].sum())
            uncond = e1
        else:
            secs = _distinct_in_window(sqa_exp, sqa, "section_id", lo, hi)
            docs = _distinct_in_window(sqa_clicks, sqa, "corpus_id", lo, hi)
            sq = pd.DataFrame({"thread_id": sqa["thread_id"], "secs": secs.values, "docs": docs.values})
            n_all = len(sq)
            n_exp = int((sq["secs"] >= 1).sum())
            ex = sq[sq["secs"] >= 1]
            e1, e2 = int((ex["docs"] >= 1).sum()), int((ex["docs"] >= 2).sum())
            uncond = int((sq["docs"] >= 1).sum())
        rows.append(
            {
                "variant": name,
                "window": window_label,
                "tool": "SQA",
                "n_cohort_threads": n_all,
                "n_content_threads": n_exp,
                "content_rate_pct": round(n_exp / n_all * 100, 2),
                "n_click1_given_content": e1,
                "click1_given_content_pct": round(e1 / n_exp * 100, 2) if n_exp else np.nan,
                "n_click2_given_content": e2,
                "click2_given_content_pct": round(e2 / n_exp * 100, 2) if n_exp else np.nan,
                "n_click3_given_content": "",
                "click3_given_content_pct": "",
                "click1_unconditional_pct": round(uncond / n_all * 100, 2),
                "note": notes,
            }
        )
    return pd.DataFrame(rows)


def build_data_quality(pf: pd.DataFrame, sqa: pd.DataFrame, pos: pd.DataFrame, con: sqlite3.Connection) -> pd.DataFrame:
    rows = []

    def add(check: str, value, note: str):
        rows.append({"check": check, "value": value, "note": note})

    n_q = con.execute("SELECT COUNT(*) FROM queries").fetchone()[0]
    n_thr = con.execute("SELECT COUNT(DISTINCT thread_id) FROM queries").fetchone()[0]
    dmin, dmax = con.execute("SELECT MIN(query_ts), MAX(query_ts) FROM queries").fetchone()
    add("queries 行数 / 唯一 thread 数", f"{n_q:,} / {n_thr:,}", f"查询时间 {dmin[:10]} ~ {dmax[:10]} UTC")

    # 全量点击相对首次查询的时间戳偏移
    click_all = pd.read_sql_query(
        """
        WITH fq AS (SELECT thread_id, MIN(query_ts) AS qts FROM queries GROUP BY thread_id)
        SELECT c.thread_id, fq.qts, c.click_ts FROM clicks c JOIN fq ON fq.thread_id = c.thread_id
        """,
        con,
    )
    d_click = (pd.to_datetime(click_all["click_ts"]) - pd.to_datetime(click_all["qts"])).dt.total_seconds() / 3600.0
    pre = d_click < 0
    add(
        "clicks 早于首次查询（全量）",
        f"{pre.sum():,} 行（{pre.mean() * 100:.2f}%）",
        f"涉及 {click_all.loc[pre, 'thread_id'].nunique():,} 个 thread；早于 1 小时以上 {int((d_click < -1).sum()):,} 行",
    )
    add("clicks 相对首次查询的最早偏移", f"{d_click.min():.1f} 小时", "存在时钟偏移/回溯记录，故主口径容忍 -1h")

    # 全量章节展开相对首次查询的偏移
    exp_all = pd.read_sql_query(
        """
        WITH fq AS (SELECT thread_id, MIN(query_ts) AS qts FROM queries WHERE tool='sqa' GROUP BY thread_id)
        SELECT e.thread_id, fq.qts, e.expand_ts FROM section_expansions e JOIN fq ON fq.thread_id = e.thread_id
        """,
        con,
    )
    d_exp = (pd.to_datetime(exp_all["expand_ts"]) - pd.to_datetime(exp_all["qts"])).dt.total_seconds() / 3600.0
    add(
        "section_expansions 早于首次查询（全量）",
        f"{int((d_exp < 0).sum()):,} 行（{(d_exp < 0).mean() * 100:.1f}%）",
        f"早于 1 小时以上 {int((d_exp < -1).sum()):,} 行；最早 {d_exp.min():.1f} 小时",
    )

    n_shown_pf = int((pf["n_shown_unique"] > 0).sum())
    add(
        "PF 队列展示覆盖率",
        f"{n_shown_pf:,} / {len(pf):,}（{n_shown_pf / len(pf) * 100:.2f}%）",
        "未展示线程可能为失败/超时/无结果，日志无法区分，不宜直接称为放弃",
    )
    n_sec = int((sqa["n_sections"] > 0).sum())
    add("SQA 队列报告章节覆盖率", f"{n_sec:,} / {len(sqa):,}（{n_sec / len(sqa) * 100:.2f}%）", "报告章节 100% 存在，故漏斗从「是否展开章节」开始")

    # 位置 999 异常占位
    n999 = con.execute("SELECT COUNT(*) FROM pf_shown WHERE result_position = 999").fetchone()[0]
    add("pf_shown 中 result_position=999 的占位行", f"{n999:,} 行", "位置分析中排除；仅影响 0.0003% 的展示行")

    # 点击 — 展示匹配率（窗口内、去重 corpus 对）
    valid_pairs = _first_query_clicks(con, "pf")[["thread_id", "corpus_id"]].drop_duplicates()
    matched_clicks = int(pos["clicks"].sum())
    add(
        "PF 有效点击可与展示列表匹配（队列、窗口内去重 pair）",
        f"{matched_clicks:,} / {len(valid_pairs):,}（{matched_clicks / len(valid_pairs) * 100:.2f}%）",
        "未匹配的点击仍计入漏斗点击阶段，但不进入位置 CTR（可能为结果页缓存/跨会话点击）",
    )
    add("分析观察窗口", "[-1h, +7d]（相对首次查询）", "队列截止 2025-08-20，数据截止 2025-08-27，保证至少 7 天观察期")
    add("队列长度", f"{COHORT_DAYS} 天（{COHORT_START[:10]} ~ {COHORT_END[:10]}）", "避开 section_expansions 2025-06-03 才开始的左截断")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def main():
    if not DB_PATH.exists():
        sys.exit(f"缺少数据库：{DB_PATH}；请先运行 scripts/01_build_db.py")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    print("[1/5] 运行 SQL 漏斗与位置 CTR ...", flush=True)
    pf, sqa, pos = load_data(con)
    print(f"  PF threads={len(pf):,}; SQA threads={len(sqa):,}; positions={len(pos):,}", flush=True)

    print("[2/5] 汇总漏斗与位置 CTR ...", flush=True)
    funnels = build_funnels(pf, sqa)
    exact_pos, pos_bins = build_position_tables(pos)
    funnels.to_csv(OUT_DIR / "real_funnels.csv", index=False, encoding="utf-8-sig")
    exact_pos.to_csv(OUT_DIR / "real_position_ctr_exact.csv", index=False, encoding="utf-8-sig")
    pos_bins.to_csv(OUT_DIR / "real_position_ctr_bins.csv", index=False, encoding="utf-8-sig")

    print("[3/5] 分群与显著性检验（two-proportion z / chi-square / Holm） ...", flush=True)
    segments = build_segments(pf, sqa)
    segments.to_csv(OUT_DIR / "real_segments.csv", index=False, encoding="utf-8-sig")
    print(segments[["tool", "dimension", "segment", "n", "events", "rate_pct", "p_value", "p_holm"]].to_string(index=False))

    print("[4/5] 数据质量与窗口敏感性 ...", flush=True)
    quality = build_data_quality(pf, sqa, pos, con)
    sensitivity = build_sensitivity(pf, sqa, con)
    quality.to_csv(OUT_DIR / "real_data_quality.csv", index=False, encoding="utf-8-sig")
    sensitivity.to_csv(OUT_DIR / "real_sensitivity.csv", index=False, encoding="utf-8-sig")
    print(quality.to_string(index=False))
    print(sensitivity[["variant", "tool", "n_content_threads", "content_rate_pct", "click1_given_content_pct", "click1_unconditional_pct"]].to_string(index=False))

    # ---------- summary JSON ----------
    def funnel_dict(tool: str):
        sub = funnels[funnels["tool"] == tool].sort_values("step_order")
        out = {}
        for _, r in sub.iterrows():
            out[r["step_key"]] = {
                "name": r["step_name"],
                "n": int(r["n_threads"]),
                "share_of_start_pct": float(r["share_of_start_pct"]),
                "step_conversion_pct": None if r["step_conversion_pct"] == "" else float(r["step_conversion_pct"]),
                "step_drop_pct": None if r["step_drop_pct"] == "" else float(r["step_drop_pct"]),
                "lost_from_prev": int(r["lost_from_prev"]),
            }
        return out

    pf_f, sqa_f = funnel_dict("PF"), funnel_dict("SQA")
    pf_daily = len(pf) / COHORT_DAYS
    sqa_daily = len(sqa) / COHORT_DAYS
    pf_shown_daily = pf_f["s2_shown"]["n"] / COHORT_DAYS
    sqa_exp_daily = sqa_f["s2_expand1"]["n"] / COHORT_DAYS
    summary = {
        "dataset": "Asta Interaction Dataset (allenai/asta-user-interactions)",
        "source_url": "https://huggingface.co/datasets/allenai/asta-user-interactions",
        "license": "ODC-BY 1.0",
        "cohort_start_utc": COHORT_START,
        "cohort_end_utc": COHORT_END,
        "cohort_days": COHORT_DAYS,
        "event_window_hours": [-1, 168],
        "n_pf_threads": len(pf),
        "n_sqa_threads": len(sqa),
        "n_threads_total": len(pf) + len(sqa),
        "daily_avg": {
            "pf_threads": round(pf_daily, 1),
            "pf_shown_threads": round(pf_shown_daily, 1),
            "sqa_threads": round(sqa_daily, 1),
            "sqa_expanded_threads": round(sqa_exp_daily, 1),
        },
        "funnels": {"PF": pf_f, "SQA": sqa_f},
        "position_ctr": {
            "n_exact_positions": int(len(exact_pos)),
            "total_impressions": int(pos["impressions"].sum()),
            "matched_clicks": int(pos["clicks"].sum()),
            "pos0_ctr_pct": float(pos_bins.loc[pos_bins["pos_min"] == 0, "ctr_pct"].iloc[0]),
            "pos40plus_ctr_pct": float(pos_bins.loc[pos_bins["position_bin"] == "40+", "ctr_pct"].iloc[0]),
            "top10_impression_share_pct": round(float(pos_bins.loc[pos_bins["pos_max"] <= 9, "impression_share_pct"].sum()), 1),
            "top10_click_share_pct": round(float(pos_bins.loc[pos_bins["pos_max"] <= 9, "click_share_pct"].sum()), 1),
        },
        "ab_baselines": {
            "PF": {
                "metric": "展示≥1条结果后 7 日内点击≥1篇文献",
                "baseline_pct": round(pf_f["s3_click1"]["n"] / pf_f["s2_shown"]["n"] * 100, 2),
                "daily_exposed_threads": round(pf_shown_daily, 1),
            },
            "SQA": {
                "metric": "展开≥1个章节后 7 日内点击≥1篇引用",
                "baseline_pct": round(sqa_f["s3_click1"]["n"] / sqa_f["s2_expand1"]["n"] * 100, 2),
                "daily_exposed_threads": round(sqa_exp_daily, 1),
            },
        },
    }
    (OUT_DIR / "real_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[5/5] 已输出 data/out/real_*.csv 与 real_summary.json", flush=True)
    con.close()


if __name__ == "__main__":
    main()