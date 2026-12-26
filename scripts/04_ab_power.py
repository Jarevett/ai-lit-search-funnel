# -*- coding: utf-8 -*-
"""真实基线下的 A/B 实验样本量与 14 天可检测 MDE。

输入：data/out/real_summary.json
输出：data/out/real_ab_power.csv, data/out/real_ab_plan_14d.csv

口径：
- 显著性水平 alpha=0.05（双侧），power=0.80，50/50 流量分割；
- 基线来自真实 Asta 日志：PF = 展示结果后 7 日内点击 >=1 篇（39.79%），
  SQA = 展开章节后 7 日内点击 >=1 篇引用（17.46%）；
- 公开数据已移除 user_id，无法估计用户内相关系数 ICC；因此按 14 天窗口内
  平均每个用户 m=2.5 个会话的规划假设，做 ICC=0/0.02/0.05/0.10 敏感性，
  方差膨胀 DEFF = 1 + (m - 1) * ICC（按用户随机分组）。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "out"
ALPHA = 0.05
POWER = 0.80
TRAFFIC_SPLIT = 0.5
ASSUMED_THREADS_PER_USER = 2.5
ICCS = [0.0, 0.02, 0.05, 0.10]
MDES_PP = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]


def n_per_group(p1: float, mde: float, alpha: float = ALPHA, power: float = POWER) -> int:
    """两个独立比例的样本量（每组），正态近似。p1/mde 均为小数。"""
    p2 = p1 + mde
    if not (0 < p1 < 1 and 0 < p2 < 1):
        raise ValueError((p1, mde))
    pbar = (p1 + p2) / 2.0
    za = norm.ppf(1.0 - alpha / 2.0)
    zb = norm.ppf(power)
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(math.ceil(num / (mde**2)))


def mde_from_n(p1: float, n: int, alpha: float = ALPHA, power: float = POWER) -> float:
    """给定每组样本量，二分求可检测的绝对 MDE（小数）。"""
    lo, hi = 1e-6, min(0.99 - p1, 0.5)
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if n_per_group(p1, mid, alpha, power) <= n:
            hi = mid
        else:
            lo = mid
    return hi


def deff(icc: float, m: float = ASSUMED_THREADS_PER_USER) -> float:
    return 1.0 + (m - 1.0) * icc


def main():
    summary = json.loads((OUT_DIR / "real_summary.json").read_text(encoding="utf-8"))
    tools = [
        ("PF", "PaperFinder：展示≥1条结果后 7 日内点击≥1篇文献"),
        ("SQA", "ScholarQA：展开≥1个章节后 7 日内点击≥1篇引用"),
    ]
    power_rows, plan_rows = [], []
    for tool, metric in tools:
        base = summary["ab_baselines"][tool]
        p1 = base["baseline_pct"] / 100.0
        daily = base["daily_exposed_threads"]  # 可进入实验的日均暴露会话数（当前全量流量）
        for mde_pp in MDES_PP:
            for icc in ICCS:
                d = deff(icc)
                n_raw = n_per_group(p1, mde_pp / 100.0)
                n_adj = int(math.ceil(n_raw * d))
                days = n_adj / (daily * TRAFFIC_SPLIT)
                power_rows.append(
                    {
                        "tool": tool,
                        "metric": metric,
                        "baseline_pct": round(p1 * 100, 2),
                        "mde_pp": mde_pp,
                        "target_pct": round((p1 + mde_pp / 100.0) * 100, 2),
                        "relative_lift_pct": round(mde_pp / (p1 * 100) * 100, 1),
                        "icc": icc,
                        "assumed_threads_per_user_14d": ASSUMED_THREADS_PER_USER,
                        "deff": round(d, 3),
                        "n_per_group_no_clustering": n_raw,
                        "n_per_group_with_clustering": n_adj,
                        "total_n_with_clustering": n_adj * 2,
                        "daily_exposed_threads": daily,
                        "days_needed_100pct_traffic_5050": round(days, 1),
                        "weeks_needed_100pct_traffic_5050": round(days / 7.0, 1),
                    }
                )
        for icc in ICCS:
            d = deff(icc)
            available_14d = int(math.floor(daily * 14 * TRAFFIC_SPLIT / d))
            mde = mde_from_n(p1, available_14d)
            plan_rows.append(
                {
                    "tool": tool,
                    "metric": metric,
                    "baseline_pct": round(p1 * 100, 2),
                    "icc": icc,
                    "deff": round(d, 3),
                    "daily_exposed_threads": daily,
                    "days": 14,
                    "traffic_share": 1.0,
                    "n_per_group_effective": available_14d,
                    "total_threads_effective": available_14d * 2,
                    "detectable_mde_pp": round(mde * 100, 2),
                    "detectable_relative_lift_pct": round(mde / p1 * 100, 1),
                }
            )
    power = pd.DataFrame(power_rows)
    plan = pd.DataFrame(plan_rows)
    power.to_csv(OUT_DIR / "real_ab_power.csv", index=False, encoding="utf-8-sig")
    plan.to_csv(OUT_DIR / "real_ab_plan_14d.csv", index=False, encoding="utf-8-sig")

    print("== 每组样本量（ICC=0 / 2.5 会话每人）==")
    print(
        power[power["icc"] == 0][
            ["tool", "baseline_pct", "mde_pp", "n_per_group_no_clustering", "days_needed_100pct_traffic_5050"]
        ].to_string(index=False)
    )
    print("\n== 14 天 / 100% 流量 / 50:50 可检测 MDE ==")
    print(
        plan[["tool", "baseline_pct", "icc", "deff", "n_per_group_effective", "detectable_mde_pp", "detectable_relative_lift_pct"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()