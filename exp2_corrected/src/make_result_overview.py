# -*- coding: utf-8 -*-
"""Draw the corrected Experiment-2 result overview (Fig. 5).

Inputs : results/corrected_metrics.json, results/split_audit.json
Outputs: figures/图5_修正版结果总览.png and .pdf
Run    : python src/make_result_overview.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures"

BLUE = "#235B88"; TEAL = "#1A8276"; ORANGE = "#BD682B"; GRAY = "#8B97A1"
INK = "#20364C"; MUTED = "#5B6B7C"; CARD_FC = "#F8FAFC"; CARD_EC = "#D8E1E9"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 10,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
})

r = json.loads((RES / "corrected_metrics.json").read_text(encoding="utf-8"))
a = json.loads((RES / "split_audit.json").read_text(encoding="utf-8"))
m = r["scores"]; c = a["corrected"]
fc = c["frame_counts"]; ec = c["episode_counts"]; ex = c["excluded_val_duplicates"], c["excluded_test_duplicates"]
paper = r["paper"]

fig = plt.figure(figsize=(13.2, 7.45), dpi=220)
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")

# ---------- title ----------
bg.text(0.028, 0.962, "实验二修正版｜冻结 LeWM 表示可高精度读出位置",
        fontsize=21, fontweight="bold", color=INK, va="top")
bg.text(0.030, 0.913,
        "TwoRoom · 官方投影头 192→2048→192（冻结）· 按原始 episode 划分 64 / 16 / 20 · 测试集 3,427 帧 / 20 个 episode",
        fontsize=10.2, color=MUTED, va="top")


def card(x, y, w, h, title, tag_color):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.012",
                                facecolor=CARD_FC, edgecolor=CARD_EC, lw=1.1, zorder=0))
    bg.add_patch(FancyBboxPatch((x + 0.012, y + h - 0.030), 0.0045, 0.020,
                                boxstyle="round,pad=0.0,rounding_size=0.002",
                                facecolor=tag_color, edgecolor="none", zorder=1))
    bg.text(x + 0.024, y + h - 0.020, title, fontsize=12.6, fontweight="bold",
            color=INK, va="top", zorder=2)


card(0.025, 0.170, 0.315, 0.705, "① 修正后的评测协议", BLUE)
card(0.352, 0.170, 0.305, 0.705, "② 与论文 Table 3 对照：Pearson r", TEAL)
card(0.669, 0.170, 0.306, 0.705, "③ 位置误差：每坐标 RMSE（像素）", ORANGE)

# ---------- panel A: protocol ----------
AX, AY, AW, AH = 0.025, 0.170, 0.315, 0.705
IN_X, IN_W = 0.044, 0.276


def flow_box(y, h, title, sub, fc="#FFFFFF", ec="#C9D8E5", title_color=INK):
    bg.add_patch(FancyBboxPatch((IN_X, y), IN_W, h, boxstyle="round,pad=0.002,rounding_size=0.008",
                                facecolor=fc, edgecolor=ec, lw=1.0, zorder=1))
    bg.text(IN_X + IN_W / 2, y + h * 0.66, title, ha="center", va="center",
            fontsize=10.1, fontweight="bold", color=title_color, zorder=2)
    bg.text(IN_X + IN_W / 2, y + h * 0.28, sub, ha="center", va="center",
            fontsize=8.2, color=MUTED, zorder=2)


def down_arrow(y1, y2):
    bg.add_patch(FancyArrowPatch((IN_X + IN_W / 2, y1), (IN_X + IN_W / 2, y2),
                                 arrowstyle="-|>", mutation_scale=12, lw=1.25, color="#8093A3", zorder=2))


flow_box(0.765, 0.068, "19,614 帧 / 100 个原始 episode", "来自实验一规划评估轨迹（220 条）")
down_arrow(0.763, 0.748)
flow_box(0.672, 0.070, "冻结 ViT-Tiny → 192 维 CLS", "官方 encoder 权重；不重新训练")
down_arrow(0.670, 0.655)
flow_box(0.579, 0.070, "官方投影头：192 → 2048 → 192", "BatchNorm + GELU；严格加载 9 个官方权重键")
down_arrow(0.577, 0.562)

bg.text(0.1825, 0.550, "按原始 episode 重新划分 + 剔除跨集合精确重复特征", ha="center", va="top",
        fontsize=8.9, fontweight="bold", color=INK, zorder=2)

mini = [
    ("拟合", ec["fit"], fc["fit"], "64 ep", BLUE, "#EAF2F9"),
    ("验证", ec["val"], fc["val"], "16 ep", TEAL, "#E8F4F1"),
    ("测试", ec["test"], fc["test"], "20 ep", ORANGE, "#FBF0E6"),
]
box_w, box_gap = 0.084, 0.012
for i, (name, nep, nfr, ep_txt, col, fcol) in enumerate(mini):
    bx = IN_X + i * (box_w + box_gap)
    bg.add_patch(FancyBboxPatch((bx, 0.453), box_w, 0.078, boxstyle="round,pad=0.001,rounding_size=0.006",
                                facecolor=fcol, edgecolor=col, lw=1.0, zorder=1))
    bg.text(bx + box_w / 2, 0.507, name, ha="center", va="center", fontsize=8.6, color=col, fontweight="bold", zorder=2)
    bg.text(bx + box_w / 2, 0.484, ep_txt, ha="center", va="center", fontsize=9.4, color=INK, fontweight="bold", zorder=2)
    bg.text(bx + box_w / 2, 0.465, f"{nfr:,} 帧", ha="center", va="center", fontsize=7.9, color=MUTED, zorder=2)

bg.text(0.1825, 0.437, f"验证剔除 {ex[0]} 帧 · 测试剔除 {ex[1]} 帧（{sum(fc.values()) + sum(ex):,} → {sum(fc.values()):,} 帧）",
        ha="center", va="top", fontsize=8.1, color=MUTED, zorder=2)
bg.text(0.1825, 0.410, "任意两组 episode 重叠 = 0 · 精确重复特征重叠 = 0", ha="center", va="top",
        fontsize=8.4, fontweight="bold", color=TEAL, zorder=2)
bg.plot([IN_X, IN_X + IN_W], [0.390, 0.390], color="#D5DEE7", lw=1.0, zorder=2)

bg.text(0.044, 0.372, "探针设置（冻结表示，不更新 backbone）", va="top", fontsize=8.3, color=MUTED, fontweight="bold", zorder=2)
bg.text(0.044, 0.342, "OLS / Ridge(λ=0.01)：开发集 15,801 帧（fit ∪ val）", va="top", fontsize=8.3, color=INK, zorder=2)
bg.text(0.044, 0.314, "MLP 192-256-256-2 ReLU：120 轮，按验证集选最优（epoch 100）", va="top", fontsize=8.3, color=INK, zorder=2)
bg.text(0.044, 0.286, "测试评价：3,427 帧独立 episode（不参与任何选模）", va="top", fontsize=8.4, color=INK, fontweight="bold", zorder=2)
bg.text(0.044, 0.256, "指标：Pearson r（展平 x/y，另报分坐标）· 标准化 MSE · 像素 RMSE", va="top", fontsize=7.8, color=MUTED, zorder=2)

# ---------- panel B: Pearson r vs paper ----------
ax1 = fig.add_axes([0.421, 0.365, 0.224, 0.415])
labels_b = ["论文 Linear", "修正版 Linear", "论文 MLP", "修正版 MLP"]
vals_b = [paper["Linear"]["pearson_r"], m["Linear"]["pearson_r_flat"],
          paper["MLP"]["pearson_r"], m["MLP"]["pearson_r_flat"]]
cols_b = [GRAY, BLUE, GRAY, ORANGE]
ypos = list(range(4))
x_lo, x_hi = 0.9953, 1.00045
for yv, v, col in zip(ypos, vals_b, cols_b):
    ax1.hlines(yv, x_lo, v, color=col, alpha=0.22, lw=2.2)
    ax1.scatter([v], [yv], s=64, color=col, zorder=3)
    ax1.annotate(f"{v:.5f}", (v, yv), xytext=(0, 10), textcoords="offset points",
                 ha="center", va="bottom", fontsize=8.5, color=INK)
ax1.set_xlim(x_lo, x_hi); ax1.set_ylim(-0.55, 3.65)
ax1.set_yticks(ypos); ax1.set_yticklabels(labels_b, fontsize=8.7, color=INK)
ax1.set_xticks([0.996, 0.998, 1.000]); ax1.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
ax1.tick_params(axis="x", labelsize=8.2, length=3); ax1.tick_params(axis="y", length=0)
ax1.set_xlabel("Pearson r（展平 x/y，越接近 1 越好）", fontsize=8.8, color=MUTED, labelpad=6)
ax1.grid(axis="x", alpha=0.16); ax1.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax1.spines[s].set_visible(False)
ax1.spines["bottom"].set_color("#B8C5D0")

bg.text(0.366, 0.305, f"修正版 Ridge r = {m['Ridge']['pearson_r_flat']:.5f}（与 OLS 几乎一致）",
        fontsize=8.4, color=INK, va="top", zorder=2)
bg.text(0.366, 0.276, "MLP 为 seed=42 单次；本机 5 seed 范围 0.99936–0.99960",
        fontsize=8.0, color=MUTED, va="top", zorder=2)
bg.text(0.366, 0.247, "论文 MLP 的 1.000 为两位小数舍入值",
        fontsize=8.0, color=MUTED, va="top", zorder=2)

# ---------- panel C: RMSE ----------
ax2 = fig.add_axes([0.768, 0.365, 0.190, 0.415])
cats = ["Mean\n基线", "OLS /\nRidge", "MLP"]
vals_c = [m["Mean"]["rmse_pixel"], m["Ridge"]["rmse_pixel"], m["MLP"]["rmse_pixel"]]
cols_c = [GRAY, TEAL, ORANGE]
bars = ax2.bar(range(3), vals_c, width=0.58, color=cols_c, zorder=3)
for b, v in zip(bars, vals_c):
    ax2.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 4), textcoords="offset points",
                 ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=INK)
ax2.set_ylim(0, 70); ax2.set_yticks([0, 20, 40, 60])
ax2.set_xticks(range(3)); ax2.set_xticklabels(cats, fontsize=8.5, color=INK)
ax2.tick_params(axis="y", labelsize=8.0); ax2.tick_params(axis="x", length=0)
ax2.set_ylabel("RMSE / px（越小越好）", fontsize=8.8, color=MUTED, labelpad=5)
ax2.grid(axis="y", alpha=0.16); ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.spines["left"].set_color("#B8C5D0"); ax2.spines["bottom"].set_color("#B8C5D0")

bg.text(0.685, 0.305, f"标准化 MSE：Linear {m['Linear']['mse_standardized']:.5f} · MLP {m['MLP']['mse_standardized']:.6f}",
        fontsize=8.1, color=INK, va="top", zorder=2)
bg.text(0.685, 0.277, f"Mean 基线标准化 MSE：{m['Mean']['mse_standardized']:.3f}",
        fontsize=8.0, color=MUTED, va="top", zorder=2)
bg.text(0.685, 0.247, "原版（旧切分，存在 episode 重叠）：",
        fontsize=8.0, color=MUTED, va="top", zorder=2)
bg.text(0.685, 0.220, "Ridge 4.08 px · MLP 0.63 px",
        fontsize=8.0, color=MUTED, va="top", zorder=2)

# ---------- bottom conclusion band ----------
bg.add_patch(FancyBboxPatch((0.025, 0.028), 0.950, 0.120, boxstyle="round,pad=0.002,rounding_size=0.010",
                            facecolor="#EEF4F9", edgecolor="#C9D8E5", lw=1.0, zorder=0))
bg.add_patch(FancyBboxPatch((0.025, 0.028), 0.006, 0.120, boxstyle="round,pad=0.0,rounding_size=0.003",
                            facecolor=BLUE, edgecolor="none", zorder=1))
bg.text(0.043, 0.126,
        f"结论｜冻结 LeWM 表示中的位置可被高精度读出：修正版 Linear r = {m['Linear']['pearson_r_flat']:.5f}（论文 {paper['Linear']['pearson_r']:.3f}）、MLP r = {m['MLP']['pearson_r_flat']:.5f}（论文 {paper['MLP']['pearson_r']:.3f} 舍入）；OLS/Ridge {m['Ridge']['rmse_pixel']:.2f} px、MLP {m['MLP']['rmse_pixel']:.2f} px，远低于 Mean 基线 {m['Mean']['rmse_pixel']:.2f} px。",
        fontsize=8.7, color=INK, va="top", zorder=2)
bg.text(0.043, 0.091,
        "口径｜修正前后测试集与特征定义同时改变，误差变化不能归因于单一修改；论文 MSE 标准化口径未公开；MLP 单次数字随 seed/torch 版本在第 4–5 位小数波动（5 seed：0.99936–0.99960）。",
        fontsize=8.1, color=MUTED, va="top", zorder=2)
bg.text(0.043, 0.057,
        "解读｜单帧位置可读出 ≠ 长距离规划容易：规划还依赖动作条件动态预测与 CEM 搜索（实验一：公开配置 86%、附录配置 10%）。",
        fontsize=8.1, color=MUTED, va="top", zorder=2)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "图5_修正版结果总览.png", dpi=220)
fig.savefig(OUT / "图5_修正版结果总览.pdf")
plt.close(fig)
print("saved", (OUT / "图5_修正版结果总览.png").resolve(), (OUT / "图5_修正版结果总览.pdf").resolve())
