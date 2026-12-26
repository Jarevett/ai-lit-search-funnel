# -*- coding: utf-8 -*-
"""生成真实 Asta 分析图表。

输出：
- figures/funnel_dropoff.png  主图：PF 与 SQA 双漏斗 + 最大流失标注
- figures/pf_position_ctr.png 补充图：PaperFinder 结果位置 CTR 与曝光/点击份额
运行：python scripts/03_make_chart.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "out"
FIG_DIR = ROOT / "figures"

# 配色：米白底、海军蓝、砖红，与简历/README 风格一致
CREAM = "#F7F3EC"
CARD = "#EFE8DC"
TRACK = "#E5DCCE"
NAVY = "#1D3557"
NAVY_DARK = "#15263D"
BRICK = "#B54833"
BRICK_LIGHT = "#F2DDD5"
GOLD = "#C9973E"
SLATE = "#6F8AA0"
MUTED = "#6B6257"
WHITE = "#FFFFFF"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def fmt(n: int) -> str:
    return f"{int(n):,}"


def draw_funnel_panel(ax, sub: pd.DataFrame, title: str, subtitle: str, insight_placeholder: bool = False):
    """在单个坐标轴上绘制纵向漏斗。"""
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.30, 4.50)
    ax.axis("off")

    n_rows = len(sub)
    ys = [4, 3, 2, 1, 0][:n_rows]
    # 相邻步骤的步内转化 / 流失；找最大流失步骤
    drops = []
    for i in range(1, n_rows):
        prev_n = int(sub.iloc[i - 1]["n_threads"])
        cur_n = int(sub.iloc[i]["n_threads"])
        drops.append((prev_n - cur_n) / prev_n)
    worst_idx = max(range(1, n_rows), key=lambda i: drops[i - 1])  # 目标步骤索引

    for i, (_, row) in enumerate(sub.iterrows()):
        y = ys[i]
        share = float(row["share_of_start_pct"])
        n = int(row["n_threads"])

        # 行标题：步骤名 + 会话数 / 占起始队列比例
        ax.text(0.3, y + 0.285, row["step_name"], fontsize=11.8, color=NAVY, fontweight="bold", va="center", ha="left")
        val = f"{fmt(n)} 会话 · {share:.1f}%"
        ax.text(99.3, y + 0.285, val, fontsize=10.5, color=NAVY, va="center", ha="right")

        # 轨道与填充条
        track = FancyBboxPatch(
            (0, y - 0.155), 99.6, 0.31,
            boxstyle="round,pad=0,rounding_size=0.10",
            facecolor=TRACK, edgecolor="none", zorder=1,
        )
        ax.add_patch(track)
        fill = FancyBboxPatch(
            (0, y - 0.155), max(share, 1.2) * 0.996, 0.31,
            boxstyle="round,pad=0,rounding_size=0.10",
            facecolor=BRICK if i == worst_idx else NAVY,
            edgecolor="none", zorder=2,
        )
        ax.add_patch(fill)

        # 步骤之间的转化 / 流失说明
        if i < n_rows - 1:
            nxt = sub.iloc[i + 1]
            conv = float(nxt["step_conversion_pct"])
            drop = float(nxt["step_drop_pct"])
            lost = int(nxt["lost_from_prev"])
            y_tr = y - 0.445
            if i + 1 == worst_idx:
                box = FancyBboxPatch(
                    (0, y_tr - 0.115), 99.6, 0.235,
                    boxstyle="round,pad=0,rounding_size=0.08",
                    facecolor=BRICK_LIGHT, edgecolor="none", zorder=1,
                )
                ax.add_patch(box)
                ax.text(
                    1.8, y_tr,
                    f"最大流失  ·  步内转化 {conv:.1f}%  ·  流失 {drop:.1f}%（{fmt(lost)} 个会话）",
                    fontsize=10.4, color=BRICK, fontweight="bold", va="center", ha="left", zorder=3,
                )
            else:
                ax.text(
                    1.3, y_tr,
                    f"↓ 步内转化 {conv:.1f}%  ·  流失 {drop:.1f}%（{fmt(lost)}）",
                    fontsize=9.6, color=MUTED, va="center", ha="left",
                )

    # 面板标题（位于坐标轴上方）
    ax.text(0, 1.125, title, transform=ax.transAxes, fontsize=15.5, color=NAVY, fontweight="bold", va="bottom")
    ax.text(0, 1.055, subtitle, transform=ax.transAxes, fontsize=9.8, color=MUTED, va="bottom")

    if insight_placeholder:
        # SQA 只有 4 步，在底部空白处补口径说明
        card = FancyBboxPatch(
            (0, 0.02), 99.6, 0.58,
            boxstyle="round,pad=0,rounding_size=0.10",
            facecolor=CARD, edgecolor="none", zorder=1,
        )
        ax.add_patch(card)
        ax.text(
            2.0, 0.31,
            "口径说明：公开数据中 SQA 报告章节覆盖率 100%，\n「报告生成」不是可观测流失步骤，第一步分化是「是否展开章节」。",
            fontsize=9.2, color=MUTED, va="center", ha="left", linespacing=1.45,
        )


def make_main_chart(funnels: pd.DataFrame, summary: dict):
    pf = funnels[funnels["tool"] == "PF"].sort_values("step_order").reset_index(drop=True)
    sqa = funnels[funnels["tool"] == "SQA"].sort_values("step_order").reset_index(drop=True)

    fig = plt.figure(figsize=(16, 9.6), dpi=200, facecolor=CREAM)

    # 顶栏标题
    fig.text(0.045, 0.962, "真实 AI 文献检索日志：用户在哪一步流失最多？", fontsize=24, color=NAVY, fontweight="bold", va="top")
    subtitle = (
        "公开真实日志 Asta Interaction Dataset（AI2 / allenai，ODC-BY 1.0）  ·  "
        "2025-06-03 至 2025-08-20 首次查询（79 天）  ·  127,119 个会话  ·  事件窗 [-1h, +7d]"
    )
    fig.text(0.045, 0.915, subtitle, fontsize=10.6, color=MUTED, va="top")

    ax_pf = fig.add_axes([0.045, 0.205, 0.445, 0.585])
    ax_sqa = fig.add_axes([0.535, 0.205, 0.445, 0.585])

    draw_funnel_panel(
        ax_pf, pf,
        "PaperFinder（PF）· AI2 论文检索",
        "5 步漏斗：发起检索 → 展示结果 → 点击 ≥1 / ≥2 / ≥3 篇不同文献",
    )
    draw_funnel_panel(
        ax_sqa, sqa,
        "ScholarQA（SQA）· AI2 引用问答",
        "4 步漏斗：提交问题 → 展开报告章节 → 点击 ≥1 / ≥2 篇不同引用",
        insight_placeholder=True,
    )

    # 底部核心发现卡片
    card = FancyBboxPatch(
        (0.045, 0.048), 0.91, 0.105,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        transform=fig.transFigure, facecolor=NAVY_DARK, edgecolor="none", zorder=1,
    )
    fig.patches.append(card)
    fig.text(0.066, 0.137, "核心发现", fontsize=10.2, color=GOLD, fontweight="bold", va="center")
    fig.text(
        0.066, 0.108,
        "两种工具的最大流失都不是「没有内容」，而是「看到内容后不点击」：",
        fontsize=12.2, color=WHITE, fontweight="bold", va="center",
    )
    fig.text(
        0.066, 0.077,
        (
            f"PF 展示 → 点击第 1 篇流失 {summary['funnels']['PF']['s3_click1']['step_drop_pct']:.1f}%"
            f"（步内转化 {summary['funnels']['PF']['s3_click1']['step_conversion_pct']:.1f}%）；"
            f"SQA 展开章节 → 点击引用流失 {summary['funnels']['SQA']['s3_click1']['step_drop_pct']:.1f}%"
            f"（步内转化 {summary['funnels']['SQA']['s3_click1']['step_conversion_pct']:.1f}%）。"
        ),
        fontsize=11.0, color="#D5DEE8", va="center",
    )

    # 页脚来源
    fig.text(
        0.045, 0.024,
        "数据：allenai/asta-user-interactions（Hugging Face，ODC-BY 1.0）   ·   分析代码与口径：github.com/Jarevett/ai-lit-search-funnel   ·   事件窗 [-1h, +7d] 容忍服务端小幅时钟偏移",
        fontsize=8.4, color="#8B8073", va="center",
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "funnel_dropoff.png"
    fig.savefig(out, dpi=200, facecolor=CREAM)
    plt.close(fig)
    print("saved", out)


def make_position_chart(bins: pd.DataFrame, summary: dict):
    fig = plt.figure(figsize=(14.5, 6.6), dpi=200, facecolor=CREAM)

    fig.text(0.045, 0.955, "位置效应：PaperFinder 的点击高度集中在结果前列", fontsize=20.5, color=NAVY, fontweight="bold", va="top")
    total_imp = int(bins["impressions"].sum())
    matched_clicks = int(bins["clicks"].sum())
    fig.text(
        0.045, 0.892,
        f"曝光级去重（thread × corpus，首次出现位置）  ·  {total_imp:,} 次曝光 / {matched_clicks:,} 次可匹配点击  ·  位置 999 异常占位已排除",
        fontsize=10.0, color=MUTED, va="top",
    )

    # ---- 左图：各位置分箱 CTR ----
    ax1 = fig.add_axes([0.055, 0.155, 0.53, 0.655])
    ax1.set_facecolor(CREAM)
    x = list(range(len(bins)))
    colors = [BRICK] + [NAVY] * (len(bins) - 1)
    bars = ax1.bar(x, bins["ctr_pct"], width=0.68, color=colors, zorder=3)
    for xi, v in zip(x, bins["ctr_pct"]):
        ax1.text(xi, v + 0.55, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.8, color=NAVY, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(bins["position_bin"], fontsize=10.2, color=NAVY)
    ax1.set_xlabel("结果位置（0 = 第 1 位；40+ 共 959 个位置）", fontsize=10.3, color=MUTED, labelpad=7)
    ax1.set_ylabel("点击率 CTR（%）", fontsize=10.3, color=MUTED, labelpad=6)
    ax1.set_ylim(0, 23.5)
    ax1.set_yticks([0, 5, 10, 15, 20])
    ax1.tick_params(axis="y", labelsize=9.5, colors=MUTED, length=0)
    ax1.tick_params(axis="x", length=0, pad=4)
    ax1.grid(axis="y", color="#DDD3C4", linewidth=0.8, zorder=0)
    for spine in ("top", "right", "left"):
        ax1.spines[spine].set_visible(False)
    ax1.spines["bottom"].set_color("#BEB2A1")

    pos0_ctr = float(bins.loc[bins["pos_min"] == 0, "ctr_pct"].iloc[0])
    pos40_ctr = float(bins.loc[bins["position_bin"] == "40+", "ctr_pct"].iloc[0])
    ax1.text(0.985, 0.95, f"第 1 位 CTR = {pos0_ctr:.2f}%", transform=ax1.transAxes, fontsize=11.2, color=BRICK, fontweight="bold", va="top", ha="right")
    ax1.text(0.985, 0.885, f"第 40 位之后仅 {pos40_ctr:.2f}%（约 1/{pos0_ctr / pos40_ctr:.0f}）", transform=ax1.transAxes, fontsize=10.2, color=MUTED, va="top", ha="right")

    # ---- 右图：曝光 vs 点击份额（100% 堆叠条）----
    ax2 = fig.add_axes([0.655, 0.345, 0.30, 0.455])
    ax2.set_facecolor(CREAM)
    ax_leg = fig.add_axes([0.655, 0.145, 0.32, 0.175])
    ax_leg.axis("off")

    def share_group(lo, hi):
        sub = bins[(bins["pos_min"] >= lo) & (bins["pos_max"] <= hi)]
        return float(sub["impression_share_pct"].sum()), float(sub["click_share_pct"].sum())

    groups = [
        ("第 1 位", 0, 0, BRICK),
        ("第 2–3 位", 1, 2, NAVY),
        ("第 4–10 位", 3, 9, GOLD),
        ("第 11–40 位", 10, 39, SLATE),
        ("第 40 位以后", 40, 10_000, "#C9BFB1"),
    ]
    imp_vals, clk_vals, legend_labels, legend_colors = [], [], [], []
    for label, lo, hi, color in groups:
        imp, clk = share_group(lo, hi)
        imp_vals.append(imp)
        clk_vals.append(clk)
        legend_labels.append(f"{label}：{clk:.1f}% 点击 / {imp:.1f}% 曝光")
        legend_colors.append(color)

    rows = [("点击", clk_vals), ("曝光", imp_vals)]
    ys = [1, 0]
    for y, (name, vals) in zip(ys, rows):
        left = 0.0
        for (label, _, _, color), v in zip(groups, vals):
            width = v
            if width >= 6.5:
                ax2.barh(y, width, left=left, height=0.36, color=color, edgecolor=CREAM, linewidth=1.2, zorder=3)
                ax2.text(
                    left + width / 2.0, y, f"{v:.1f}%",
                    ha="center", va="center", fontsize=9.2 if width < 9 else 9.8,
                    color=WHITE if color in (BRICK, NAVY, SLATE) else NAVY,
                    fontweight="bold", zorder=4,
                )
            else:
                ax2.barh(y, width, left=left, height=0.36, color=color, edgecolor=CREAM, linewidth=1.2, zorder=3)
            left += width
    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=11.0, color=NAVY, fontweight="bold")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.55, 1.92)
    ax2.set_xticks([])
    ax2.tick_params(axis="y", length=0, pad=8)
    for spine in ax2.spines.values():
        spine.set_visible(False)

    ax2.text(0, 1.58, "曝光 vs 点击的份额分布", fontsize=12.0, color=NAVY, fontweight="bold", va="center")
    ax2.text(0, 1.36, "前 10 位只拿到 16.4% 曝光，却贡献 65.3% 点击", fontsize=9.8, color=BRICK, fontweight="bold", va="center")

    # 图例（独立 axes，避免遮挡条形）
    for i, (label, color) in enumerate(zip(legend_labels, legend_colors)):
        y = 0.92 - i * 0.19
        ax_leg.add_patch(plt.Rectangle((0.0, y - 0.045), 0.035, 0.09, transform=ax_leg.transAxes, facecolor=color, edgecolor="none"))
        ax_leg.text(0.055, y, label, transform=ax_leg.transAxes, fontsize=9.3, color=MUTED, va="center", ha="left")

    fig.text(
        0.045, 0.028,
        "数据：allenai/asta-user-interactions（Hugging Face，ODC-BY 1.0）   ·   PaperFinder 79 天队列，事件窗 [-1h, +7d]   ·   未匹配到展示列表的点击仍计入漏斗点击，但不进入位置 CTR",
        fontsize=8.2, color="#8B8073", va="center",
    )

    out = FIG_DIR / "pf_position_ctr.png"
    fig.savefig(out, dpi=200, facecolor=CREAM)
    plt.close(fig)
    print("saved", out)


def main():
    funnels = pd.read_csv(OUT_DIR / "real_funnels.csv")
    bins = pd.read_csv(OUT_DIR / "real_position_ctr_bins.csv")
    summary = json.loads((OUT_DIR / "real_summary.json").read_text(encoding="utf-8"))
    make_main_chart(funnels, summary)
    make_position_chart(bins, summary)


if __name__ == "__main__":
    main()