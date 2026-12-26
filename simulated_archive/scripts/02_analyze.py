# -*- coding: utf-8 -*-
"""读取 SQL 查询结果，完成置信区间、分群检验、稳健性检验与重搜率分析。

输入：data/lit_search.sqlite（由 00_generate_data.py + 01_load.py 生成）
输出：data/out/*.csv
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "lit_search.sqlite"
OUT = ROOT / "data" / "out"
SQL = ROOT / "sql"
Z = float(norm.ppf(0.975))

STEP_CN = {1: "发起检索", 2: "获得结果", 3: "浏览结果", 4: "打开文献", 5: "有效动作"}
SEG_CN = {
    "query_type": {"keyword": "关键词", "natural_language": "自然语言问句"},
    "device": {"web": "Web 端", "mobile": "移动端", "desktop": "桌面客户端"},
    "user_type": {
        "undergraduate": "本科生",
        "grad": "硕博研究生",
        "faculty": "高校教师/科研人员",
        "industry": "企业研发人员",
    },
}


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    """二项比例的 Wilson 95% 置信区间（返回百分比 0-100）。"""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (100 * (centre - half), 100 * (centre + half))


def two_prop_test(k1: int, n1: int, k2: int, n2: int) -> dict:
    """两比例 z 检验（双侧），返回 a-b 的差值与未合并标准误的 95% CI。"""
    p1, p2 = k1 / n1, k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se_pool
    p_val = 2 * norm.sf(abs(z))
    se_diff = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    diff = p1 - p2
    return {
        "diff_pp": 100 * diff,
        "ci_low_pp": 100 * (diff - Z * se_diff),
        "ci_high_pp": 100 * (diff + Z * se_diff),
        "z": z,
        "p_value": p_val,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * pvals[idx]))
        adj[idx] = val
        prev = val
    return adj.tolist()


def run_sql(con: sqlite3.Connection, name: str) -> pd.DataFrame:
    return pd.read_sql_query((SQL / name).read_text(encoding="utf-8"), con)


def funnel_from_flags(flags: pd.DataFrame) -> pd.DataFrame:
    """flags: session_id + s1..s5 (0/1)。返回与 01_funnel.sql 同结构的漏斗表。"""
    cols = ["s1_submit", "s2_results", "s3_browse", "s4_open", "s5_value"]
    counts = [int(flags[c].sum()) for c in cols]
    total = counts[0]
    rows = []
    for i, n in enumerate(counts, start=1):
        prev = counts[i - 2] if i > 1 else None
        rows.append(
            {
                "step_no": i,
                "step_name": STEP_CN[i],
                "sessions": n,
                "prev_sessions": prev,
                "drop_sessions": (prev - n) if prev is not None else None,
                "overall_conversion_pct": 100 * n / total,
                "step_conversion_pct": (100 * n / prev) if prev else None,
                "step_drop_pct": (100 * (prev - n) / prev) if prev else None,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)

    # ---------- 1. 整体漏斗 ----------
    funnel = run_sql(con, "01_funnel.sql")
    lo, hi = [], []
    for _, r in funnel.iterrows():
        if pd.isna(r["prev_sessions"]):
            lo.append(np.nan); hi.append(np.nan)
        else:
            a, b = wilson(int(r["sessions"]), int(r["prev_sessions"]))
            lo.append(a); hi.append(b)
    funnel["step_conv_ci_low_pct"] = lo
    funnel["step_conv_ci_high_pct"] = hi
    # 步内流失率 = 1 - 步内转化率，其 95% CI 由转化率的 Wilson 区间镜像得到
    funnel["step_drop_ci_low_pct"] = 100 - funnel["step_conv_ci_high_pct"]
    funnel["step_drop_ci_high_pct"] = 100 - funnel["step_conv_ci_low_pct"]
    funnel.to_csv(OUT / "funnel_overall.csv", index=False, encoding="utf-8-sig")

    # 最大流失环节（按「步内流失率」与「占全部会话的流失 pp」两种口径一起看）
    f2 = funnel.dropna(subset=["step_drop_pct"]).copy()
    worst_rate = f2.loc[f2["step_drop_pct"].idxmax()]
    worst_pp = f2.loc[f2["drop_pp_of_total"].idxmax()]
    assert int(worst_rate["step_no"]) == int(worst_pp["step_no"]), "两种口径的最大流失步骤不一致"

    # ---------- 2. 分群漏斗 ----------
    seg = run_sql(con, "02_funnel_by_segment.sql")
    seg["segment_cn"] = [SEG_CN[d].get(s, s) for d, s in zip(seg["dimension"], seg["segment"])]
    seg["browse_to_open_pct"] = 100 * seg["s4_open"] / seg["s3_browse"]
    ci = [wilson(int(k), int(n)) for k, n in zip(seg["s4_open"], seg["s3_browse"])]
    seg["browse_to_open_ci_low_pct"] = [c[0] for c in ci]
    seg["browse_to_open_ci_high_pct"] = [c[1] for c in ci]
    seg["overall_value_pct"] = 100 * seg["s5_value"] / seg["s1_submit"]
    seg.to_csv(OUT / "funnel_by_segment.csv", index=False, encoding="utf-8-sig")

    # ---------- 3. 分群差异检验（Holm 校正） ----------
    def get_row(dim: str, segment: str) -> pd.Series:
        return seg[(seg["dimension"] == dim) & (seg["segment"] == segment)].iloc[0]

    comparisons = [
        ("query_type", "natural_language", "keyword", "自然语言问句 vs 关键词"),
        ("device", "mobile", "web", "移动端 vs Web 端"),
        ("device", "desktop", "web", "桌面客户端 vs Web 端"),
        ("user_type", "faculty", "undergraduate", "高校教师/科研人员 vs 本科生"),
        ("user_type", "grad", "undergraduate", "硕博研究生 vs 本科生"),
        ("user_type", "industry", "undergraduate", "企业研发人员 vs 本科生"),
    ]
    tests = []
    for dim, a, b, label in comparisons:
        ra, rb = get_row(dim, a), get_row(dim, b)
        t = two_prop_test(int(ra["s4_open"]), int(ra["s3_browse"]), int(rb["s4_open"]), int(rb["s3_browse"]))
        tests.append(
            {
                "dimension": dim,
                "comparison": label,
                "group_a": SEG_CN[dim][a],
                "group_b": SEG_CN[dim][b],
                "n_a": int(ra["s3_browse"]), "k_a": int(ra["s4_open"]), "rate_a_pct": float(ra["browse_to_open_pct"]),
                "n_b": int(rb["s3_browse"]), "k_b": int(rb["s4_open"]), "rate_b_pct": float(rb["browse_to_open_pct"]),
                **t,
            }
        )
    tests_df = pd.DataFrame(tests)
    tests_df["p_holm"] = holm_adjust(tests_df["p_value"].tolist())
    tests_df.to_csv(OUT / "segment_tests.csv", index=False, encoding="utf-8-sig")

    # ---------- 4. 稳健性 / 敏感性检验 ----------
    ev = pd.read_sql_query(
        "SELECT e.session_id, e.event_type, q.seq, s.user_id, u.signup_date "
        "FROM events e JOIN queries q ON q.query_id = e.query_id "
        "JOIN sessions s ON s.session_id = e.session_id "
        "JOIN users u ON u.user_id = s.user_id",
        con,
    )
    ev["flag"] = 1

    def flags_for(sub: pd.DataFrame) -> pd.DataFrame:
        p = sub.pivot_table(index="session_id", columns="event_type", values="flag", aggfunc="max").fillna(0)
        out = pd.DataFrame(index=p.index)
        out["s1_submit"] = p.get("query_submit", 0)
        out["s2_results"] = p.get("results_rendered", 0)
        out["s3_browse"] = p.get("result_browse", 0)
        out["s4_open"] = p.get("doc_open", 0)
        out["s5_value"] = p.get("value_action", 0)
        return out.astype(int).reset_index()

    scen = {
        "主口径：全部会话·任一次尝试": (ev, "24000 个会话；同一会话内重搜后到达也算到达"),
        "仅首次检索尝试": (ev[ev["seq"] == 1], "只用每个会话第 1 次检索的事件，排除重搜带来的成功"),
        "仅老用户（注册满 30 天）": (ev[ev["signup_date"] <= "2026-10-02"], "注册日期 <= 2026-10-02"),
        "仅新用户（注册不满 30 天）": (ev[ev["signup_date"] > "2026-10-02"], "注册日期 > 2026-10-02"),
    }
    sens_rows = []
    for name, (sub, note) in scen.items():
        f = funnel_from_flags(flags_for(sub))
        f.insert(0, "scenario", name)
        f.insert(1, "note", note)
        worst = f.dropna(subset=["step_drop_pct"]).sort_values("step_drop_pct", ascending=False).iloc[0]
        f["scenario_biggest_drop_step"] = f"{int(worst['step_no'] - 1)}→{int(worst['step_no'])} {worst['step_name']}"
        f["scenario_biggest_drop_pct"] = round(float(worst["step_drop_pct"]), 2)
        sens_rows.append(f)
    sens = pd.concat(sens_rows, ignore_index=True)
    sens.to_csv(OUT / "sensitivity.csv", index=False, encoding="utf-8-sig")

    # ---------- 5. 流失后是否重搜 ----------
    flags = flags_for(ev)
    qcount = pd.read_sql_query("SELECT session_id, COUNT(*) AS n_queries FROM queries GROUP BY session_id", con)
    flags = flags.merge(qcount, on="session_id", how="left")
    flags = flags.merge(pd.read_sql_query("SELECT session_id, device, user_id FROM sessions", con), on="session_id")
    sequences = {2: ("s2_results", "s3_browse", "获得结果→浏览结果"),
                 3: ("s3_browse", "s4_open", "浏览结果→打开文献"),
                 4: ("s4_open", "s5_value", "打开文献→有效动作")}
    retry_rows = []
    for k, (a, b, label) in sequences.items():
        step_name = STEP_CN[k] if k in STEP_CN else ""
        dropped = flags[(flags[a] == 1) & (flags[b] == 0)]
        retried = dropped[dropped["n_queries"] > 1]
        retry_rows.append(
            {
                "step": f"{k}→{k + 1}",
                "step_label": label,
                "dropped_sessions": int(len(dropped)),
                "dropped_with_retry": int(len(retried)),
                "retry_share_pct": round(100 * len(retried) / len(dropped), 2) if len(dropped) else np.nan,
            }
        )
    retry_df = pd.DataFrame(retry_rows)
    retry_df.to_csv(OUT / "retry_after_drop.csv", index=False, encoding="utf-8-sig")

    # ---------- 6. 相关性分层 ----------
    rel = run_sql(con, "03_relevance_buckets.sql")
    rel.to_csv(OUT / "open_rate_by_relevance.csv", index=False, encoding="utf-8-sig")

    # ---------- 7. 汇总 JSON（供图表/README 引用数字） ----------
    n_users = int(pd.read_sql_query("SELECT COUNT(DISTINCT user_id) FROM sessions", con).iloc[0, 0])
    n_queries = int(pd.read_sql_query("SELECT COUNT(*) FROM queries", con).iloc[0, 0])
    n_events = int(pd.read_sql_query("SELECT COUNT(*) FROM events", con).iloc[0, 0])
    seg_map = {
        f"{r['dimension']}:{r['segment']}": {
            "sessions": int(r["sessions"]),
            "browse_n": int(r["s3_browse"]),
            "open_k": int(r["s4_open"]),
            "browse_to_open_pct": round(float(r["browse_to_open_pct"]), 2),
            "overall_value_pct": round(float(r["overall_value_pct"]), 2),
        }
        for _, r in seg.iterrows()
    }
    summary = {
        "n_sessions": int(funnel.iloc[0]["sessions"]),
        "n_active_users": n_users,
        "n_queries": n_queries,
        "n_events": n_events,
        "steps": funnel.where(pd.notna(funnel), None).to_dict(orient="records"),
        "biggest_drop": {
            "from_step": int(worst_rate["step_no"]) - 1,
            "to_step": int(worst_rate["step_no"]),
            "from_name": STEP_CN[int(worst_rate["step_no"]) - 1],
            "to_name": worst_rate["step_name"],
            "drop_sessions": int(worst_rate["drop_sessions"]),
            "step_drop_pct": float(worst_rate["step_drop_pct"]),
            "drop_pp_of_total": float(worst_rate["drop_pp_of_total"]),
            "step_conversion_pct": float(worst_rate["step_conversion_pct"]),
        },
        "second_drop": {
            "from_step": int(f2.sort_values("step_drop_pct", ascending=False).iloc[1]["step_no"]) - 1,
            "to_step": int(f2.sort_values("step_drop_pct", ascending=False).iloc[1]["step_no"]),
            "to_name": f2.sort_values("step_drop_pct", ascending=False).iloc[1]["step_name"],
            "step_drop_pct": float(f2.sort_values("step_drop_pct", ascending=False).iloc[1]["step_drop_pct"]),
            "drop_pp_of_total": float(f2.sort_values("step_drop_pct", ascending=False).iloc[1]["drop_pp_of_total"]),
        },
        "segments": seg_map,
        "segment_tests": tests_df.replace({np.nan: None}).to_dict(orient="records"),
        "retry": retry_df.replace({np.nan: None}).to_dict(orient="records"),
        "relevance": rel.to_dict(orient="records"),
    }
    # 按 scenario 组装敏感性检验摘要
    sens_list = []
    for name, g in sens.groupby("scenario", sort=False):
        g = g.reset_index(drop=True)
        sens_list.append(
            {
                "scenario": name,
                "n_sessions": int(g.loc[0, "sessions"]),
                "step2_drop_pct": None if pd.isna(g.loc[1, "step_drop_pct"]) else round(float(g.loc[1, "step_drop_pct"]), 2),
                "step3_drop_pct": None if pd.isna(g.loc[2, "step_drop_pct"]) else round(float(g.loc[2, "step_drop_pct"]), 2),
                "step4_drop_pct": None if pd.isna(g.loc[3, "step_drop_pct"]) else round(float(g.loc[3, "step_drop_pct"]), 2),
                "step5_drop_pct": None if pd.isna(g.loc[4, "step_drop_pct"]) else round(float(g.loc[4, "step_drop_pct"]), 2),
                "biggest_drop": g.loc[0, "scenario_biggest_drop_step"],
                "biggest_drop_pct": float(g.loc[0, "scenario_biggest_drop_pct"]),
            }
        )
    summary["sensitivity"] = sens_list
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    con.close()

    print("== 整体漏斗 ==")
    print(funnel.to_string(index=False))
    print("\n== 最大流失 ==", worst_rate["step_no"], ":", worst_rate["step_name"], float(worst_rate["step_drop_pct"]))
    print("\n== 分群（浏览→打开）==")
    print(seg[["dimension", "segment_cn", "s3_browse", "s4_open", "browse_to_open_pct"]].to_string(index=False))
    print("\n== 差异检验 ==")
    print(tests_df[["comparison", "rate_a_pct", "rate_b_pct", "diff_pp", "p_value", "p_holm"]].to_string(index=False))
    print("\n== 重搜 ==")
    print(retry_df.to_string(index=False))
    print("\n== 敏感性 ==")
    for s in sens_list:
        print(s)
    print("\n== 相关性分层 ==")
    print(rel.to_string(index=False))


if __name__ == "__main__":
    main()