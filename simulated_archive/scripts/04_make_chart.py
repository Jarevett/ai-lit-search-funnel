# -*- coding: utf-8 -*-
"""生成一张说明核心发现的图：整体漏斗 + 最大流失环节的分群拆解。

输出：figures/funnel_dropoff.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "out"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# 中文字体：优先系统自带雅黑
for cand in ["Microsoft YaHei", "Microsoft YaHei UI", "SimHei", "Noto Sans CJK SC", "PingFang SC"]:
    if any(cand.lower() in f.name.lower() for f in fm.fontManager.ttflist):
        FONT = cand
        break
else:
    FONT = "DejaVu Sans"
plt.rcParams["font.sans-serif"] = [FONT, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 配色：米白底 + 深海军蓝 + 砖红强调
BG = "#FAF8F3"
INK = "#16283C"
NAVY = "#1B3A57"
BLUE = "#2E5A82"
STEEL = "#5F7C96"
ACCENT = "#C0503A"
GOLD = "#A98452"
GRID = "#D9D3C7"
TEXT_GRAY = "#5E6B78"

funnel = pd.read_csv(OUT / "funnel_overall.csv")
seg = pd.read_csv(OUT / "funnel_by_segment.csv")
tests = pd.read_csv(OUT / "segment_tests.csv")
summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))


def seg_rate(dim: str, segment: str) -> float:
    r = seg[(seg["dimension"] == dim) & (seg["segment"] == segment)].iloc[0]
    return float(r["browse_to_open_pct"])


def test_diff(label: str) -> float:
    return float(tests[tests["comparison"] == label].iloc[0]["diff_pp"])


fig = plt.figure(figsize=(13.6, 8.0), dpi=220, facecolor=BG)
gs = fig.add_gridspec(1, 2, width_ratios=[1.36, 1.0], left=0.115, right=0.985, top=0.765, bottom=0.115, wspace=0.57)

# ============================================================
# 标题区
# ============================================================
nl_rate = seg_rate("query_type", "natural_language")
kw_rate = seg_rate("query_type", "keyword")
mob_rate = seg_rate("device", "mobile")
web_rate = seg_rate("device", "web")

fig.text(0.035, 0.958,
         "最大流失在「浏览结果 → 打开文献」：每 10 位浏览者约 4 位没点开任何文献",
         fontsize=19.0, fontweight="bold", color=INK, ha="left", va="top")
fig.text(0.035, 0.907,
         f"AI 文献检索漏斗分析（模拟数据）  ·  {summary['n_sessions']:,} 个会话 · {summary['n_active_users']:,} 名活跃用户 · {summary['n_events']:,} 条事件",
         fontsize=11.5, color=TEXT_GRAY, ha="left", va="top")
fig.text(0.035, 0.872,
         f"自然语言问句的打开率 {nl_rate:.1f}%，比关键词低 {abs(test_diff('自然语言问句 vs 关键词')):.1f} 个百分点；"
         f"移动端 {mob_rate:.1f}%，比 Web 端低 {abs(test_diff('移动端 vs Web 端')):.1f} 个百分点",
         fontsize=11.5, color=ACCENT, fontweight="bold", ha="left", va="top")

# ============================================================
# 左：整体漏斗
# ============================================================
ax = fig.add_subplot(gs[0, 0])
ax.set_facecolor(BG)
ys = np.arange(len(funnel))[::-1].astype(float)  # 4,3,2,1,0
pcts = funnel["overall_conversion_pct"].to_numpy()
sessions = funnel["sessions"].to_numpy().astype(int)
colors = [NAVY, NAVY, NAVY, ACCENT, "#7C90A4"]

for y, p, n, c in zip(ys, pcts, sessions, colors):
    ax.add_patch(FancyBboxPatch((0, y - 0.31), p, 0.62, boxstyle="round,pad=0,rounding_size=0.03",
                                linewidth=0, facecolor=c, mutation_aspect=0.06, zorder=3))
    ax.text(1.8, y, f"{p:.1f}%", va="center", ha="left", color="white", fontsize=14.5, fontweight="bold", zorder=4)
    ax.text(p - 1.8, y, f"{n:,} 个会话", va="center", ha="right", color="white",
            fontsize=10.8, alpha=0.96, zorder=4)

step_labels = ["① 发起检索", "② 获得结果", "③ 浏览结果", "④ 打开文献", "⑤ 有效转化"]
ax.set_yticks(ys)
ax.set_yticklabels(step_labels, fontsize=12.4, color=INK, fontweight="bold")
ax.tick_params(axis="y", length=0, pad=8)

# 第 2、3 步的步内流失（小字灰色）；第 4、5 步用更醒目的 callout
for i in (1, 2):
    r = funnel.iloc[i]
    ax.text(99.8, ys[i] + 0.5, f"▼ 流失 {r['step_drop_pct']:.1f}%  ·  {int(r['drop_sessions']):,} 个会话",
            ha="right", va="center", fontsize=9.3, color=TEXT_GRAY, zorder=5)

# 最大流失：③→④，写在第四根柱子右侧的空白区
r4 = funnel.iloc[3]
ax.text(60.2, 1.30, "最大流失  ③ 浏览结果 → ④ 打开文献", ha="left", va="center",
        fontsize=11.0, color=ACCENT, fontweight="bold")
ax.text(60.2, 1.08, f"步内流失 {r4['step_drop_pct']:.1f}%  ·  {int(r4['drop_sessions']):,} 个会话", ha="left", va="center",
        fontsize=12.6, color=ACCENT, fontweight="bold")
ax.text(60.2, 0.84, "每 10 位浏览者约 4 位没点开任何文献；\n前两步流失均不足 3%：问题不在“搜不到结果”。",
        ha="left", va="top", fontsize=9.4, color=INK, linespacing=1.5)

# 次要流失：④→⑤，写在第五根柱子右侧的空白区
r5 = funnel.iloc[4]
ax.text(40.5, 0.0, f"▼ 流失 {r5['step_drop_pct']:.1f}%  ·  {int(r5['drop_sessions']):,} 个会话",
        ha="left", va="center", fontsize=9.4, color=TEXT_GRAY)

ax.set_xlim(0, 100)
ax.set_ylim(-0.55, 4.62)
ax.set_xticks([])
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("整体漏斗 · 每一步还剩多少会话", loc="left", fontsize=13.2, fontweight="bold", color=INK, pad=12)

# ============================================================
# 右：③→④ 打开率分群拆解
# ============================================================
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor(BG)

overall_open = float(funnel.loc[funnel["step_no"] == 4, "step_conversion_pct"].iloc[0])
ut = {r["segment"]: float(r["browse_to_open_pct"]) for _, r in seg[seg["dimension"] == "user_type"].iterrows()}
ut_min = min(ut.values())
ut_max = max(ut.values())

groups = [
    ("按首次检索类型", [
        ("自然语言问句", nl_rate, ACCENT, True),
        ("关键词", kw_rate, BLUE, False),
    ], f"差 {abs(test_diff('自然语言问句 vs 关键词')):.1f}pp", "bad"),
    ("按设备", [
        ("桌面客户端", seg_rate("device", "desktop"), STEEL, False),
        ("Web 端", web_rate, BLUE, False),
        ("移动端", mob_rate, ACCENT, True),
    ], f"差 {abs(test_diff('移动端 vs Web 端')):.1f}pp", "bad"),
    ("按用户类型", [
        ("高校教师 / 科研", ut["faculty"], BLUE, False),
        ("硕博研究生", ut["grad"], STEEL, False),
        ("企业研发人员", ut["industry"], STEEL, False),
        ("本科生", ut["undergraduate"], GOLD, False),
    ], f"最高与最低差 {ut_max - ut_min:.1f}pp", "neutral"),
]

rows = []
for gname, items, note, kind in groups:
    rows.append(("header", gname, note, kind))
    for label, rate, color, highlight in items:
        rows.append(("bar", label, rate, color, highlight))

n_rows = len(rows)
yt, tick_pos = [], []
for i, row in enumerate(rows):
    y = n_rows - 1 - i
    tick_pos.append(y)
    if row[0] == "header":
        _, gname, note, kind = row
        ax2.text(38.7, y + 0.10, gname, ha="left", va="center", fontsize=10.8, fontweight="bold", color=INK)
        ax2.text(84.0, y + 0.10, note, ha="right", va="center", fontsize=10.3,
                 color=ACCENT if kind == "bad" else TEXT_GRAY, fontweight="bold" if kind == "bad" else "normal")
        yt.append("")
    else:
        _, label, rate, color, highlight = row
        ax2.barh(y, rate - 38, left=38, height=0.56, color=color, zorder=3)
        label_x = rate + 0.55
        if abs(rate - overall_open) < 3.2:
            label_x = overall_open + 1.3
        ax2.text(label_x, y, f"{rate:.1f}%", ha="left", va="center", fontsize=10.5,
                 color=ACCENT if highlight else INK, fontweight="bold")
        yt.append(label)

ax2.set_yticks(tick_pos)
ax2.set_yticklabels(yt, fontsize=10.8, color=INK)
for tick, row in zip(ax2.get_yticklabels(), rows):
    if row[0] == "bar" and row[4]:
        tick.set_fontweight("bold")
        tick.set_color(ACCENT)
ax2.tick_params(axis="y", length=0, pad=6)

ax2.axvline(overall_open, color=INK, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
ax2.text(overall_open + 0.3, n_rows - 0.75, f"整体 {overall_open:.1f}%", ha="left", va="bottom",
         fontsize=9.4, color=INK, fontweight="bold")

ax2.set_xlim(38, 84)
ax2.set_ylim(-0.75, n_rows - 0.55)
ax2.set_xticks([40, 50, 60, 70, 80])
ax2.set_xticklabels(["40%", "50%", "60%", "70%", "80%"], fontsize=9.6, color=TEXT_GRAY)
ax2.tick_params(axis="x", length=3, color=GRID, pad=3)
for side in ["top", "right", "left"]:
    ax2.spines[side].set_visible(False)
ax2.spines["bottom"].set_color(GRID)
ax2.xaxis.grid(True, color=GRID, linewidth=0.8, alpha=0.7, zorder=0)
ax2.set_axisbelow(True)
ax2.set_title("谁流失得更严重？③→④ 打开率分群拆解", loc="left", fontsize=13.2, fontweight="bold", color=INK, pad=12)

# ============================================================
# 底部注释
# ============================================================
fig.text(0.035, 0.056,
         "口径：会话级漏斗（同一会话任一次尝试到达即算到达）；「打开文献」= 打开任意一篇文献详情；「有效转化」= 保存 / 导出引用 / 加入文献库。",
         fontsize=8.5, color=TEXT_GRAY, ha="left", va="center")
fig.text(0.035, 0.028,
         "数据：全部为程序模拟，不含真实用户数据，仅用于演示分析方法；分组差异为双侧两比例 z 检验（Holm 校正后 p < 0.001）。",
         fontsize=8.5, color=TEXT_GRAY, ha="left", va="center")

fig.savefig(FIG / "funnel_dropoff.png", dpi=220, facecolor=BG)
print("saved", FIG / "funnel_dropoff.png")