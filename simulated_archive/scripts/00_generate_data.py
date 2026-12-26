# -*- coding: utf-8 -*-
"""生成一组【模拟的】AI 文献检索行为日志。

重要声明
--------
本脚本生成的全部数据均为程序模拟，不包含任何真实用户或真实行为数据。
模拟参数（各环节转化概率、分群差异等）是作者基于常见检索产品形态做的假设，
仅用于演示分析方法；结果不能当作真实产品或真实用户的结论。

用法
----
    python scripts/00_generate_data.py [--sessions 24000] [--users 6000] [--seed 42]

输出（data/raw/）
    users.csv     用户属性
    sessions.csv  检索会话
    queries.csv   每次检索尝试（一个会话最多 3 次）
    events.csv    行为事件日志
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

USER_TYPES = ["undergraduate", "grad", "faculty", "industry"]
USER_TYPE_P = [0.30, 0.44, 0.14, 0.12]
USER_TYPE_CN = {
    "undergraduate": "本科生",
    "grad": "硕博研究生",
    "faculty": "高校教师/科研人员",
    "industry": "企业研发人员",
}
# 各用户类型的设备分布: web / mobile / desktop
DEVICE_P_BY_TYPE = {
    "undergraduate": [0.60, 0.32, 0.08],
    "grad": [0.67, 0.23, 0.10],
    "faculty": [0.72, 0.14, 0.14],
    "industry": [0.68, 0.20, 0.12],
}
# 首次提问为自然语言问句的概率
NL_P_BY_TYPE = {"undergraduate": 0.56, "grad": 0.47, "faculty": 0.38, "industry": 0.40}
CHANNELS = ["organic", "homepage", "campus", "referral", "ads"]
CHANNEL_P = [0.42, 0.24, 0.14, 0.12, 0.08]
FIELDS = ["science_eng", "econ_mgmt", "humanities", "medicine", "other"]
FIELD_P = [0.36, 0.28, 0.18, 0.12, 0.06]

# 每个会话最多尝试次数
MAX_ATTEMPTS = 3
# 各结果下的重搜（同会话再来一次检索）概率
RETRY_P = {
    "no_result": 0.42,
    "no_browse": 0.20,
    "browse_no_open": 0.26,
    "open_no_value": 0.10,
    "value": 0.12,
}


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def build_users(rng: np.random.Generator, n_users: int) -> pd.DataFrame:
    user_type = rng.choice(USER_TYPES, size=n_users, p=USER_TYPE_P)
    # 注册日期：2026-01-01 ~ 2026-10-31（约 304 天），让“老用户”有足够样本
    start = datetime(2026, 1, 1)
    signup = [
        (start + timedelta(days=int(d), hours=int(rng.integers(8, 23)))).strftime("%Y-%m-%d")
        for d in rng.integers(0, 304, size=n_users)
    ]
    return pd.DataFrame(
        {
            "user_id": [f"U{i:05d}" for i in range(1, n_users + 1)],
            "user_type": user_type,
            "signup_date": signup,
            "field": rng.choice(FIELDS, size=n_users, p=FIELD_P),
        }
    )


def sample_start_times(rng: np.random.Generator, n_sessions: int) -> list[datetime]:
    dates = [datetime(2026, 11, 1) + timedelta(days=i) for i in range(28)]
    day_w = np.array([0.68 if d.weekday() >= 5 else 1.0 for d in dates])
    day_w = day_w / day_w.sum()
    hour_w = np.array(
        [0.4, 0.2, 0.1, 0.1, 0.1, 0.2, 0.6, 1.2, 2.2, 3.4, 3.8, 3.6,
         3.0, 3.2, 3.6, 3.7, 3.5, 3.0, 2.2, 2.6, 3.4, 3.6, 3.0, 1.8]
    )
    hour_w = hour_w / hour_w.sum()
    day_idx = rng.choice(28, size=n_sessions, p=day_w)
    hours = rng.choice(24, size=n_sessions, p=hour_w)
    mins = rng.integers(0, 60, size=n_sessions)
    secs = rng.integers(0, 60, size=n_sessions)
    return [
        dates[d] + timedelta(hours=int(h), minutes=int(m), seconds=int(s))
        for d, h, m, s in zip(day_idx, hours, mins, secs)
    ]


def fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=24000)
    ap.add_argument("--users", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    RAW.mkdir(parents=True, exist_ok=True)

    users = build_users(rng, args.users)
    user_type_map = dict(zip(users["user_id"], users["user_type"]))
    # 用户层随机效应：同一用户跨会话存在稳定倾向（使 ICC > 0，样本量估算时需要设计效应）
    user_eff_open = dict(zip(users["user_id"], rng.normal(0, 0.40, args.users)))
    user_eff_value = dict(zip(users["user_id"], rng.normal(0, 0.30, args.users)))

    # 给活跃度不同的用户分配会话（少数重度用户贡献更多会话）
    activity = rng.gamma(shape=0.9, scale=1.0, size=args.users)
    activity = activity / activity.sum()
    session_users = rng.choice(users["user_id"].to_numpy(), size=args.sessions, p=activity)
    started_at = sample_start_times(rng, args.sessions)

    session_rows, query_rows, event_rows = [], [], []
    query_seq = 0
    event_seq = 0
    doc_pool = 300_000

    def add_event(sid: str, qid: str, uid: str, dt: datetime, etype: str, doc_id: str = "") -> None:
        nonlocal event_seq
        event_seq += 1
        event_rows.append(
            {
                "event_id": f"E{event_seq:07d}",
                "session_id": sid,
                "query_id": qid,
                "user_id": uid,
                "event_time": fmt(dt),
                "event_type": etype,
                "doc_id": doc_id,
            }
        )

    for i, (uid, t0) in enumerate(zip(session_users, started_at), start=1):
        sid = f"S{i:06d}"
        utype = user_type_map[uid]
        device = rng.choice(["web", "mobile", "desktop"], p=DEVICE_P_BY_TYPE[utype])
        channel = rng.choice(CHANNELS, p=CHANNEL_P)
        session_rows.append(
            {
                "session_id": sid,
                "user_id": uid,
                "started_at": fmt(t0),
                "device": device,
                "channel": channel,
            }
        )

        is_nl = rng.random() < NL_P_BY_TYPE[utype]
        t = t0
        last_t = t0
        for attempt in range(1, MAX_ATTEMPTS + 1):
            query_seq += 1
            qid = f"Q{query_seq:07d}"
            if attempt > 1:
                # 重搜：65% 沿用原查询类型，35% 换一种；时间间隔 12~120 秒
                is_nl = is_nl if rng.random() < 0.65 else (not is_nl)
                t = last_t + timedelta(seconds=float(rng.uniform(12, 120)))
            q_submit = t
            add_event(sid, qid, uid, q_submit, "query_submit")

            is_mobile = device == "mobile"
            is_desktop = device == "desktop"
            is_fac = utype == "faculty"
            is_grad = utype == "grad"
            is_ind = utype == "industry"

            p_zero = 0.050 if is_nl else 0.030
            rendered = rng.random() >= p_zero
            latency_ms = int(np.clip(rng.lognormal(mean=6.95, sigma=0.40) * (1.12 if is_nl else 1.0), 300, 12000))

            if rendered:
                result_count = int(np.clip(rng.gamma(shape=4.5, scale=12.0), 1, 250))
                rel_mean = 0.56 if is_nl else 0.60
                top1_rel = float(np.clip(rng.normal(rel_mean, 0.15), 0.05, 0.98))
            else:
                result_count = 0
                top1_rel = 0.0

            query_rows.append(
                {
                    "query_id": qid,
                    "session_id": sid,
                    "seq": attempt,
                    "submitted_at": fmt(q_submit),
                    "query_type": "natural_language" if is_nl else "keyword",
                    "result_count": result_count,
                    "top1_relevance": round(top1_rel, 4),
                    "latency_ms": latency_ms,
                }
            )

            if not rendered:
                outcome = "no_result"
                last_t = q_submit
            else:
                t_render = q_submit + timedelta(milliseconds=latency_ms)
                add_event(sid, qid, uid, t_render, "results_rendered")
                last_t = t_render

                p_browse = 0.961 if is_nl else 0.966
                if rng.random() >= p_browse:
                    outcome = "no_browse"
                else:
                    t_browse = t_render + timedelta(seconds=float(rng.uniform(1.5, 12.0)))
                    add_event(sid, qid, uid, t_browse, "result_browse")
                    last_t = max(last_t, t_browse)

                    logit_open = (
                        0.60
                        - 0.80 * is_nl
                        - 0.55 * is_mobile
                        + 0.05 * is_desktop
                        + 0.25 * is_fac
                        + 0.08 * is_grad
                        - 0.08 * is_ind
                        + 1.10 * (top1_rel - 0.58)
                        + user_eff_open[uid]
                    )
                    p_open = float(sigmoid(logit_open))
                    if rng.random() >= p_open:
                        outcome = "browse_no_open"
                    else:
                        n_open = 1 + int(rng.binomial(2, 0.30))
                        q_value = float(
                            sigmoid(
                                -0.15
                                + 0.30 * is_fac
                                + 0.18 * is_grad
                                - 0.02 * is_ind
                                + 1.00 * (top1_rel - 0.58)
                                + 0.10 * is_nl
                                + user_eff_value[uid]
                            )
                        )
                        open_times, open_docs = [], []
                        tt = t_browse
                        for k in range(n_open):
                            tt = tt + timedelta(seconds=float(rng.uniform(6, 45) if k == 0 else rng.uniform(20, 150)))
                            did = f"D{int(rng.integers(1, doc_pool + 1)):06d}"
                            add_event(sid, qid, uid, tt, "doc_open", did)
                            open_times.append(tt)
                            open_docs.append(did)
                        last_t = max(last_t, tt)
                        # 每打开一篇都有 q_value 的概率触发保存/导出/引用等有效动作
                        hit = rng.random(size=n_open) < q_value
                        if hit.any():
                            idx = int(np.argmax(hit))
                            t_val = open_times[idx] + timedelta(seconds=float(rng.uniform(4, 60)))
                            add_event(sid, qid, uid, t_val, "value_action", open_docs[idx])
                            last_t = max(last_t, t_val)
                            outcome = "value"
                        else:
                            outcome = "open_no_value"

            # 是否在同一会话内继续检索
            if attempt < MAX_ATTEMPTS and rng.random() < RETRY_P[outcome]:
                continue
            break

    sessions = pd.DataFrame(session_rows)
    queries = pd.DataFrame(query_rows)
    events = pd.DataFrame(event_rows)

    users.to_csv(RAW / "users.csv", index=False, encoding="utf-8")
    sessions.to_csv(RAW / "sessions.csv", index=False, encoding="utf-8")
    queries.to_csv(RAW / "queries.csv", index=False, encoding="utf-8")
    events.to_csv(RAW / "events.csv", index=False, encoding="utf-8")

    # 抽样一份便于在 GitHub 上直接浏览
    events.sample(n=min(1000, len(events)), random_state=args.seed).sort_values("event_id").to_csv(
        RAW / "sample_events.csv", index=False, encoding="utf-8"
    )

    print(f"users={len(users):,} sessions={len(sessions):,} queries={len(queries):,} events={len(events):,}")
    print(f"avg queries/session={len(queries) / len(sessions):.2f}  avg events/session={len(events) / len(sessions):.2f}")


if __name__ == "__main__":
    main()