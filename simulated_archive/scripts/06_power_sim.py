# -*- coding: utf-8 -*-
"""用蒙特卡洛模拟校验 A/B 样本量：解析公式算出的用户数，实际检验功效够不够？

方法：
1. 从真实模拟数据估计的基线打开率 p1 与用户层 ICC（见 03_ab_power.py / ab_power.json）出发，
   构造 logistic-normal 用户随机效应模型：p_i = sigmoid(mu + sigma * z_i)，z_i ~ N(0,1)；
   数值校准 sigma 使二分类结局的 ICC 等于观测值（0.0355）。
2. 以 03_ab_power.py 给出的每组用户数为样本量；每个用户 14 天内的浏览会话数，用观测到的
   28 天每人浏览会话数做二项稀疏（Binomial(n_i, 14/28)），保留真实的活跃度异质性。
3. 按 user_id 整群随机（50/50）。零假设下模拟 I 类错误（应 ≈ 5%）；备择假设下把处理组
   隐变量平移 delta（数值校准到边际提升 = 目标 MDE），用按用户聚类的两比例 z 检验
   （线性化聚类稳健方差）判断是否拒绝，统计经验功效。
4. 如果经验功效与解析样本量（目标 80%）基本一致，说明 DEFF 校正与样本量估算可信。

边界：模拟假设用户随机效应服从正态、处理效应为 logit 平移且同质；仅用于校验分析设计，
不代表真实产品。随机种子固定，可复现。

输出：data/out/power_simulation.csv、data/out/power_simulation.json
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "lit_search.sqlite"
OUT = ROOT / "data" / "out"


def marginal_mean(mu: float, sigma: float, shift: float = 0.0) -> float:
    """E[sigmoid(mu + shift + sigma*Z)]，Z~N(0,1)。"""
    val, _ = quad(lambda z: expit(mu + shift + sigma * z) * norm.pdf(z), -8.0, 8.0, epsabs=1e-10)
    return float(val)


def marginal_icc(mu: float, sigma: float) -> float:
    """二分类结局的 ICC = Corr(Y_ij, Y_ik) = Var(p_i) / (p(1-p))，p_i=sigmoid(mu+sigma Z)。"""
    p = marginal_mean(mu, sigma)
    p2, _ = quad(lambda z: expit(mu + sigma * z) ** 2 * norm.pdf(z), -8.0, 8.0, epsabs=1e-10)
    return float((p2 - p * p) / (p * (1 - p)))


def cluster_robust_diff_test(y_t: np.ndarray, m_t: np.ndarray, y_c: np.ndarray, m_c: np.ndarray) -> tuple[float, float]:
    """两臂比例差（处理-对照）及按用户聚类的稳健标准误（比率估计的线性化方差）。"""
    out = []
    for y, m in ((y_t, m_t), (y_c, m_c)):
        total_m = m.sum()
        p = y.sum() / total_m
        resid = y - p * m
        g = len(m)
        var = (g / (g - 1)) * np.sum(resid ** 2) / (total_m ** 2)
        out.append((p, var))
    (p_t, v_t), (p_c, v_c) = out
    diff = p_t - p_c
    se = math.sqrt(v_t + v_c)
    return float(diff), float(se)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    power = json.loads((OUT / "ab_power.json").read_text(encoding="utf-8"))
    table = pd.read_csv(OUT / "sample_size.csv")
    p1 = power["baseline_p1_pct"] / 100.0
    icc_target = float(power["icc_user"])
    m_window = float(power["avg_browse_sessions_per_user_14d"])
    zcrit = float(norm.ppf(0.975))

    # 观测到的每人 28 天浏览会话数分布（用于 14 天窗口的二项稀疏）
    con = sqlite3.connect(DB)
    per_user_28d = pd.read_sql_query(
        """
        SELECT s.user_id, COUNT(*) AS n_browse
        FROM sessions s
        JOIN (SELECT DISTINCT session_id FROM events WHERE event_type = 'result_browse') b
          ON b.session_id = s.session_id
        GROUP BY s.user_id
        """,
        con,
    )["n_browse"].to_numpy()
    con.close()

    mu = float(math.log(p1 / (1 - p1)))
    sigma = float(brentq(lambda s: marginal_icc(mu, s) - icc_target, 0.01, 3.0, xtol=1e-8))
    icc_actual = marginal_icc(mu, sigma)

    def delta_for_mde(mde: float) -> float:
        return float(
            brentq(
                lambda d: marginal_mean(mu, sigma, d) - marginal_mean(mu, sigma) - mde,
                0.001, 1.5, xtol=1e-9,
            )
        )

    def simulate_power(n_users_group: int, delta: float, rng: np.random.Generator) -> tuple[float, float]:
        """返回 (经验拒绝率, 蒙特卡洛标准误)。"""
        rejects = 0
        for _ in range(args.reps):
            idx_t = rng.integers(0, len(per_user_28d), size=n_users_group)
            idx_c = rng.integers(0, len(per_user_28d), size=n_users_group)
            # 14 天窗口：对每人 28 天浏览会话数做 p=0.5 的二项稀疏
            m_t = rng.binomial(per_user_28d[idx_t], 0.5).astype(float)
            m_c = rng.binomial(per_user_28d[idx_c], 0.5).astype(float)
            p_t = expit(mu + delta + sigma * rng.standard_normal(n_users_group))
            p_c = expit(mu + sigma * rng.standard_normal(n_users_group))
            y_t = rng.binomial(m_t.astype(int), p_t).astype(float)
            y_c = rng.binomial(m_c.astype(int), p_c).astype(float)
            diff, se = cluster_robust_diff_test(y_t, m_t, y_c, m_c)
            if se > 0 and abs(diff / se) > zcrit:
                rejects += 1
        rate = rejects / args.reps
        mc_se = math.sqrt(rate * (1 - rate) / args.reps)
        return rate, mc_se

    rng = np.random.default_rng(args.seed)
    rows = []

    # 1) 零假设（delta=0）：用 +3pp 对应的每组用户数检验 I 类错误是否控制在 5%
    n_null = int(table.loc[table["mde_abs_pp"] == 3.0, "n_users_per_group"].iloc[0])
    rate, mse = simulate_power(n_null, 0.0, rng)
    rows.append(
        {
            "scenario": "零假设（真实提升 = 0）",
            "target_mde_pp": 0.0,
            "n_users_per_group": n_null,
            "delta_logit": 0.0,
            "empirical_reject_rate": round(rate, 4),
            "mc_se": round(mse, 4),
            "interpretation": "经验 I 类错误（目标 α=0.05）",
        }
    )

    # 2) 各目标 MDE：用解析样本量表的每组用户数
    for _, r in table.iterrows():
        mde = float(r["mde_abs_pp"]) / 100.0
        n_users = int(r["n_users_per_group"])
        delta = delta_for_mde(mde)
        rate, mse = simulate_power(n_users, delta, rng)
        rows.append(
            {
                "scenario": f"目标 MDE +{r['mde_abs_pp']:.1f}pp",
                "target_mde_pp": float(r["mde_abs_pp"]),
                "n_users_per_group": n_users,
                "delta_logit": round(delta, 4),
                "empirical_reject_rate": round(rate, 4),
                "mc_se": round(mse, 4),
                "interpretation": "经验功效（解析目标 80%）",
            }
        )

    # 2b) 敏感性缓冲：若在解析样本量上再加 10% 用户，功效能否回到 80%？
    n_3pp = int(table.loc[table["mde_abs_pp"] == 3.0, "n_users_per_group"].iloc[0])
    n_buf = int(math.ceil(n_3pp * 1.10))
    rate, mse = simulate_power(n_buf, delta_for_mde(0.03), rng)
    rows.append(
        {
            "scenario": "目标 MDE +3.0pp + 10% 用户缓冲区",
            "target_mde_pp": 3.0,
            "n_users_per_group": n_buf,
            "delta_logit": round(delta_for_mde(0.03), 4),
            "empirical_reject_rate": round(rate, 4),
            "mc_se": round(mse, 4),
            "interpretation": "加 10% 用户缓冲后的经验功效（目标 ≥80%）",
        }
    )

    # 3) 固定 14 天、100% 流量：每组会话数 / 每人 14 天会话数 得到用户数，检验可检测 MDE 的功效
    n_sessions_14d = int(power["sessions_per_group_14d"])
    n_users_14d = int(round(n_sessions_14d / m_window))
    mde_14d = float(power["mde_14d_100pct_traffic_pp"]) / 100.0
    delta_14d = delta_for_mde(mde_14d)
    rate, mse = simulate_power(n_users_14d, delta_14d, rng)
    rows.append(
        {
            "scenario": f"固定 14 天 @100% 流量（MDE +{mde_14d*100:.2f}pp）",
            "target_mde_pp": round(mde_14d * 100, 2),
            "n_users_per_group": n_users_14d,
            "delta_logit": round(delta_14d, 4),
            "empirical_reject_rate": round(rate, 4),
            "mc_se": round(mse, 4),
            "interpretation": "固定周期下的经验功效（预期 ≈80%）",
        }
    )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "power_simulation.csv", index=False, encoding="utf-8-sig")
    summary = {
        "method": "Monte Carlo, cluster-randomized by user_id, logistic-normal user random effect",
        "reps": args.reps,
        "seed": args.seed,
        "alpha_two_sided": 0.05,
        "baseline_p1_pct": round(100 * p1, 2),
        "icc_target": icc_target,
        "icc_calibrated": round(icc_actual, 4),
        "sigma_user_logit": round(sigma, 4),
        "observed_n_users_28d": int(len(per_user_28d)),
        "avg_browse_sessions_per_user_14d": m_window,
        "test": "two-proportion difference with cluster-robust (linearized) SE at user level",
        "results": rows,
    }
    (OUT / "power_simulation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"calibrated sigma={sigma:.4f} logit; ICC={icc_actual:.4f}; baseline={p1*100:.2f}%")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()