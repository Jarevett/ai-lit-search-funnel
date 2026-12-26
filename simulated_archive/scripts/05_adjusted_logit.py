# -*- coding: utf-8 -*-
"""观测性多变量调整：控制混杂后，分群差异还成立吗？

为什么需要：
- 02_analyze.py 的分群比较是「粗率」（crude）比较：自然语言问句用户可能更年轻/更偏移动端，
  设备、用户类型、检索类型之间也可能互相混杂；单看粗率会把「构成差异」误当成「分组效应」。
- 这里在「浏览过结果」的会话上拟合多变量 logistic 回归，并对同一用户的重复会话使用
  聚类稳健标准误（cluster-robust SE，按 user_id 聚类），得到调整后的 OR 与平均边际风险差
  （average marginal risk difference，g-computation）。

边界：
- 这是观察性调整，只能控制已观测变量（检索类型、设备、用户类型、Top1 相关度、结果数、延迟）；
  仍不能替代随机实验，不能控制未观测的意图/满意度（例如 H2：AI 摘要已满足需求）。
- 结论只适用于本项目模拟数据；真实数据上必须重新估计。

输入：data/lit_search.sqlite + sql/04_model_dataset.sql
输出：data/out/adjusted_logit.csv、data/out/adjusted_effects.csv、data/out/adjusted_logit.json
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "lit_search.sqlite"
OUT = ROOT / "data" / "out"
SQL = ROOT / "sql"

TERM_LABEL = {
    "const": "截距",
    "nl": "首次检索：自然语言问句（vs 关键词）",
    "mobile": "设备：移动端（vs Web 端）",
    "desktop": "设备：桌面客户端（vs Web 端）",
    "faculty": "用户：高校教师/科研人员（vs 本科生）",
    "grad": "用户：硕博研究生（vs 本科生）",
    "industry": "用户：企业研发人员（vs 本科生）",
    "rel_per_10pp": "Top1 相关度 +0.10",
    "log_results": "结果数 log(1+n) 每 +1（约 2.7 倍）",
    "latency_s": "检索延迟每 +1 秒",
}


def main() -> None:
    con = sqlite3.connect(DB)
    df = pd.read_sql_query((SQL / "04_model_dataset.sql").read_text(encoding="utf-8"), con)
    con.close()
    OUT.mkdir(parents=True, exist_ok=True)

    n_sessions = len(df)
    n_users = df["user_id"].nunique()
    baseline = float(df["s4_open"].mean())

    # ---------- 设计矩阵（参照组：关键词 / Web / 本科生） ----------
    X = pd.DataFrame(index=df.index)
    X["const"] = 1.0
    X["nl"] = (df["query_type"] == "natural_language").astype(float)
    X["mobile"] = (df["device"] == "mobile").astype(float)
    X["desktop"] = (df["device"] == "desktop").astype(float)
    X["faculty"] = (df["user_type"] == "faculty").astype(float)
    X["grad"] = (df["user_type"] == "grad").astype(float)
    X["industry"] = (df["user_type"] == "industry").astype(float)
    X["rel_per_10pp"] = df["top1_relevance"].astype(float) * 10.0  # 系数解释为相关度 +0.10
    X["log_results"] = np.log1p(df["result_count"].astype(float))
    X["latency_s"] = df["latency_ms"].astype(float) / 1000.0
    y = df["s4_open"].astype(float)

    model = sm.GLM(y, X, family=sm.families.Binomial())
    res = model.fit(cov_type="cluster", cov_kwds={"groups": df["user_id"].to_numpy()})
    if not bool(getattr(res, "converged", True)):
        raise RuntimeError("logistic regression did not converge")

    # ---------- 系数表（OR + 聚类稳健 95% CI） ----------
    ci = res.conf_int()
    coef_df = pd.DataFrame(
        {
            "term": X.columns,
            "label": [TERM_LABEL[c] for c in X.columns],
            "coef_logit": res.params.values,
            "cluster_se": res.bse.values,
            "z": res.tvalues.values,
            "p_value": res.pvalues.values,
            "odds_ratio": np.exp(res.params.values),
            "or_ci_low": np.exp(ci[0].values),
            "or_ci_high": np.exp(ci[1].values),
        }
    )
    coef_df.to_csv(OUT / "adjusted_logit.csv", index=False, encoding="utf-8-sig")

    # ---------- 调整后平均边际风险差（g-computation + 聚类稳健 delta 法） ----------
    beta = res.params.to_numpy()
    cov = res.cov_params().to_numpy()

    def avg_risk(Xmat: pd.DataFrame, b: np.ndarray) -> float:
        return float(expit(Xmat.to_numpy() @ b).mean())

    def adjusted_rd(col: str, base: float, alt: float) -> tuple[float, float, float]:
        """把 col 全设为 base / alt，其他协变量保持观察分布，返回 (RD pp, 95% CI low, high)。"""
        X0 = X.copy()
        X1 = X.copy()
        X0[col] = base
        X1[col] = alt

        def f(b: np.ndarray) -> float:
            return 100.0 * (avg_risk(X1, b) - avg_risk(X0, b))

        rd = f(beta)
        eps = 1e-5
        grad = np.empty(len(beta))
        for j in range(len(beta)):
            step = np.zeros(len(beta))
            step[j] = eps
            grad[j] = (f(beta + step) - f(beta - step)) / (2 * eps)
        se = float(np.sqrt(grad @ cov @ grad))
        return float(rd), float(rd - 1.96 * se), float(rd + 1.96 * se)

    def crude_rd(mask_alt: pd.Series, mask_base: pd.Series) -> float:
        return float(100.0 * (y[mask_alt].mean() - y[mask_base].mean()))

    effects = [
        ("query_type: NL vs keyword", "nl", 0.0, 1.0,
         crude_rd(df["query_type"] == "natural_language", df["query_type"] == "keyword")),
        ("device: mobile vs web", "mobile", 0.0, 1.0,
         crude_rd(df["device"] == "mobile", df["device"] == "web")),
        ("device: desktop vs web", "desktop", 0.0, 1.0,
         crude_rd(df["device"] == "desktop", df["device"] == "web")),
        ("user_type: faculty vs undergraduate", "faculty", 0.0, 1.0,
         crude_rd(df["user_type"] == "faculty", df["user_type"] == "undergraduate")),
        ("user_type: grad vs undergraduate", "grad", 0.0, 1.0,
         crude_rd(df["user_type"] == "grad", df["user_type"] == "undergraduate")),
        ("user_type: industry vs undergraduate", "industry", 0.0, 1.0,
         crude_rd(df["user_type"] == "industry", df["user_type"] == "undergraduate")),
        ("top1_relevance: +0.10", "rel_per_10pp", 0.0, 1.0, np.nan),
    ]
    rows = []
    for label, col, base, alt, crude in effects:
        rd, lo, hi = adjusted_rd(col, base, alt)
        rows.append(
            {
                "contrast": label,
                "crude_risk_diff_pp": None if pd.isna(crude) else round(float(crude), 2),
                "adjusted_risk_diff_pp": round(rd, 2),
                "adj_ci_low_pp": round(lo, 2),
                "adj_ci_high_pp": round(hi, 2),
                "adj_significant_0.05": bool(not (lo <= 0 <= hi)),
            }
        )
    eff_df = pd.DataFrame(rows)
    eff_df.to_csv(OUT / "adjusted_effects.csv", index=False, encoding="utf-8-sig")

    # 模型摘要
    summary = {
        "n_sessions_with_browse": int(n_sessions),
        "n_users_clusters": int(n_users),
        "baseline_open_rate_pct": round(100 * baseline, 2),
        "covariates": ["query_type", "device", "user_type", "top1_relevance", "result_count_log", "latency_s"],
        "reference_levels": {"query_type": "keyword", "device": "web", "user_type": "undergraduate"},
        "covariance": "cluster-robust by user_id (GLM Binomial, logit link)",
        "converged": bool(getattr(res, "converged", True)),
        "deviance": float(res.deviance),
        "df_resid": float(res.df_resid),
        "effects": json.loads(eff_df.to_json(orient="records", force_ascii=False)),
        "note": "Observational adjustment only; cannot replace randomized experiments or rule out unmeasured confounding.",
    }
    (OUT / "adjusted_logit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"model: n_sessions={n_sessions:,}, clusters(users)={n_users:,}, baseline={baseline*100:.2f}%")
    print("\n== 系数（cluster-robust SE by user_id）==")
    print(coef_df[["term", "coef_logit", "cluster_se", "z", "p_value", "odds_ratio", "or_ci_low", "or_ci_high"]].round(4).to_string(index=False))
    print("\n== 粗风险差 vs 调整后风险差（百分点）==")
    print(eff_df.to_string(index=False))


if __name__ == "__main__":
    main()