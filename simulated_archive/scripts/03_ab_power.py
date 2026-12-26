# -*- coding: utf-8 -*-
"""A/B 实验样本量估算（验证「浏览结果 → 打开文献」这一环的改进效果）。

方法：
1. 以主口径第 3→4 步转化率（浏览→打开）为基线 p1；
2. 双侧两比例 z 检验，alpha=0.05，power=0.80；
3. 从数据估计用户层组内相关系数 ICC，用设计效应 DEFF = 1 + (m-1)*ICC 校正
   （同一用户多会话会带来相关性，不能把会话当独立样本）；
4. 输出不同 MDE 下每组所需会话数 / 用户数 / 所需天数，以及当前流量下 14 天可检测的最小提升。

输出：data/out/ab_power.json、data/out/sample_size.csv
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "lit_search.sqlite"
OUT = ROOT / "data" / "out"

ALPHA = 0.05
POWER = 0.80
Z_A = float(norm.ppf(1 - ALPHA / 2))
Z_B = float(norm.ppf(POWER))
MDE_LIST = [0.015, 0.020, 0.025, 0.030, 0.040]
RUN_DAYS = 14
TRAFFIC_SHARE = 1.0  # 实验覆盖 100% 合格流量


def n_per_group(p1: float, p2: float) -> float:
    """两独立比例（双侧）每组样本量。"""
    pbar = (p1 + p2) / 2
    num = (Z_A * math.sqrt(2 * pbar * (1 - pbar)) + Z_B * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return num / (p2 - p1) ** 2


def icc_anova(df: pd.DataFrame, cluster_col: str, value_col: str) -> tuple[float, float, int, float]:
    """二分类结局的 ANOVA ICC 估计（不平衡簇用平均簇大小 m0 校正）。
    返回 (ICC, 平均簇大小 m, 用户数, 会话数)。"""
    g = df.groupby(cluster_col)[value_col].agg(["sum", "count"])
    k = len(g)
    n_total = int(g["count"].sum())
    p = g["sum"].sum() / n_total
    m_bar = n_total / k
    m0 = (n_total - float((g["count"] ** 2).sum()) / n_total) / (k - 1)
    ssb = float((g["count"] * (g["sum"] / g["count"] - p) ** 2).sum())
    ssw = float((g["sum"] * (1 - g["sum"] / g["count"])).sum())
    msb = ssb / (k - 1)
    msw = ssw / (n_total - k)
    icc = (msb - msw) / (msb + (m0 - 1) * msw)
    return float(max(0.0, icc)), float(m_bar), k, n_total


def main() -> None:
    con = sqlite3.connect(DB)
    q = """
    WITH session_stage AS (
        SELECT session_id,
               MAX(CASE WHEN event_type = 'result_browse' THEN 1 ELSE 0 END) AS s3_browse,
               MAX(CASE WHEN event_type = 'doc_open'     THEN 1 ELSE 0 END) AS s4_open
        FROM events GROUP BY session_id
    )
    SELECT s.user_id, ss.s4_open
    FROM session_stage ss JOIN sessions s ON s.session_id = ss.session_id
    WHERE ss.s3_browse = 1
    """
    df = pd.read_sql_query(q, con)
    con.close()

    p1 = float(df["s4_open"].mean())
    icc, m_28d, n_users_browse, n_browse_28d = icc_anova(df, "user_id", "s4_open")
    # 14 天实验窗口内的平均每用户会话数
    m_window = m_28d * RUN_DAYS / 28.0
    deff = 1 + (m_window - 1) * icc
    daily_browse = n_browse_28d / 28.0

    rows = []
    for mde in MDE_LIST:
        p2 = p1 + mde
        n_raw = n_per_group(p1, p2)
        n_sessions_group = math.ceil(n_raw * deff)
        n_users_group = math.ceil(n_sessions_group / m_window)
        days_needed = 2 * n_sessions_group / (daily_browse * TRAFFIC_SHARE)
        rows.append(
            {
                "mde_abs_pp": round(mde * 100, 1),
                "p1_pct": round(p1 * 100, 2),
                "p2_pct": round(p2 * 100, 2),
                "mde_rel_pct": round(100 * mde / p1, 1),
                "n_per_group_raw": int(math.ceil(n_raw)),
                "n_sessions_per_group": int(n_sessions_group),
                "n_users_per_group": int(n_users_group),
                "days_needed_at_100pct_traffic": round(days_needed, 1),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "sample_size.csv", index=False, encoding="utf-8-sig")

    # 按当前 100% 流量跑满 14 天，每组能拿到的会话数 & 可检测 MDE
    # 50/50 分流：每组合格会话数 = 日合格流量 * 流量占比 * 天数 / 2
    n_group_14d_raw = daily_browse * TRAFFIC_SHARE * RUN_DAYS / 2.0
    n_group_14d_eff = n_group_14d_raw / deff

    def f(mde: float) -> float:
        return n_per_group(p1, p1 + mde) - n_group_14d_eff

    mde_14d = brentq(f, 0.0005, 0.15)
    # 若只开 50% 流量
    n_group_14d_half_eff = n_group_14d_eff / 2
    mde_14d_half = brentq(lambda d: n_per_group(p1, p1 + d) - n_group_14d_half_eff, 0.0005, 0.15)

    out = {
        "baseline_p1_pct": round(p1 * 100, 2),
        "alpha_two_sided": ALPHA,
        "power": POWER,
        "n_browse_sessions_28d": n_browse_28d,
        "n_browse_users": n_users_browse,
        "avg_browse_sessions_per_user_28d": round(m_28d, 2),
        "avg_browse_sessions_per_user_14d": round(m_window, 2),
        "icc_user": round(icc, 4),
        "deff": round(deff, 3),
        "daily_browse_sessions": round(daily_browse, 1),
        "run_days": RUN_DAYS,
        "sessions_per_group_14d": int(n_group_14d_raw),
        "effective_sessions_per_group_14d": int(n_group_14d_eff),
        "mde_14d_100pct_traffic_pp": round(mde_14d * 100, 2),
        "mde_14d_50pct_traffic_pp": round(mde_14d_half * 100, 2),
        "table": rows,
    }
    (OUT / "ab_power.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"baseline p1 = {p1*100:.2f}%  (browsed sessions n={n_browse_28d:,}, users={n_users_browse:,})")
    print(f"avg sessions/user (28d) = {m_28d:.2f}; (14d window) = {m_window:.2f}")
    print(f"ICC = {icc:.4f}; DEFF = {deff:.3f}; daily browsed sessions = {daily_browse:.1f}")
    print(table.to_string(index=False))
    print(f"14d @100% traffic: n/group={int(n_group_14d_raw):,} (effective {int(n_group_14d_eff):,}) -> detectable MDE ≈ {mde_14d*100:.2f}pp")
    print(f"14d @50% traffic: detectable MDE ≈ {mde_14d_half*100:.2f}pp")


if __name__ == "__main__":
    main()