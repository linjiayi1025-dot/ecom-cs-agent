"""生成报告用图表。

每张图回答一个问题，不放"看起来很酷但没人看"的图：
  fig1  模型对比      —— 为什么选这个模型
  fig2  混淆矩阵      —— 错在哪
  fig3  阈值曲线      —— 业务上该把转人工阈值定在哪
  fig4  泛化落差      —— 主评测 vs 冷启动，这是项目最重要的发现
  fig5  逐类表现      —— 哪个意图最难
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DATA_PROC, FIGURES

# 统一视觉：无衬线、少装饰、深色文字
plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#D0D5DD",
    "axes.labelcolor": "#344054",
    "text.color": "#101828",
    "xtick.color": "#475467",
    "ytick.color": "#475467",
    "axes.grid": True,
    "grid.color": "#EAECF0",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

INK = "#101828"
BLUE = "#2E5BFF"
ORANGE = "#FF7A00"
GREY = "#98A2B3"


def fig1_model_comparison() -> None:
    data = json.loads((DATA_PROC / "model_comparison.json").read_text(encoding="utf-8"))
    comp = data["comparison"]
    names = {"dummy": "多数类基线", "svm": "TF-IDF + LinearSVC",
             "logreg": "TF-IDF + 逻辑回归"}
    ks = [k for k in ["dummy", "svm", "logreg"] if k in comp]
    vals = [comp[k]["test"]["macro_f1"] for k in ks]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([names[k] for k in ks], vals,
                  color=[GREY, BLUE, ORANGE], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                ha="center", fontsize=11, color=INK, fontweight="bold")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("测试集 macro-F1")
    ax.set_title("意图分类模型对比（主评测）", fontsize=13, fontweight="bold",
                 loc="left", pad=30)
    ax.text(0, 1.055, "选型依据：验证集 macro-F1 最高者胜出",
            transform=ax.transAxes, fontsize=9, color="#667085")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_model_comparison.png", dpi=160)
    plt.close(fig)


def fig2_confusion() -> None:
    cm = pd.read_csv(DATA_PROC / "cold_confusion_matrix.csv", index_col=0)
    from .config import INTENTS
    labels = [INTENTS.get(i, "无关") for i in cm.index]

    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    im = ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    ax.set_title("冷启动混淆矩阵：模型在没见过的句式上错在哪",
                 fontsize=13, fontweight="bold", loc="left", pad=30)
    ax.text(0, 1.035, "对角线为正确；格子里是样本数。主评测的矩阵几乎全对角，说明它看不出问题。",
            transform=ax.transAxes, fontsize=9, color="#667085")
    ax.grid(False)

    vmax = cm.values.max()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm.values[i, j]
            if v == 0:
                continue
            ax.text(j, i, str(v), ha="center", va="center", fontsize=10,
                    color="white" if v > vmax * 0.55 else INK,
                    fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="样本数")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_confusion.png", dpi=160)
    plt.close(fig)


def fig3_threshold() -> None:
    c = pd.read_csv(DATA_PROC / "confidence_curve.csv")

    fig, ax1 = plt.subplots(figsize=(7.8, 4.4))
    l1, = ax1.plot(c["threshold"], c["auto_rate"] * 100, color=BLUE, lw=2.2,
                   marker="o", ms=4, label="自动处理率")
    ax1.set_xlabel("置信度阈值")
    ax1.set_ylabel("自动处理率 (%)", color=BLUE)
    ax1.tick_params(axis="y", labelcolor=BLUE)
    ax1.set_ylim(-2, 108)

    ax2 = ax1.twinx()
    l2, = ax2.plot(c["threshold"], c["auto_accuracy"] * 100, color=ORANGE, lw=2.2,
                   marker="s", ms=4, label="自动处理准确率")
    ax2.set_ylabel("自动处理准确率 (%)", color=ORANGE)
    ax2.tick_params(axis="y", labelcolor=ORANGE)
    ax2.set_ylim(97.5, 100.3)
    ax2.grid(False)

    ax1.axvline(0.40, color=GREY, ls="--", lw=1.2)
    ax1.annotate("线上阈值 0.40\n自动处理 97.5%", xy=(0.40, 97),
                 xytext=(0.44, 78), fontsize=9, color="#475467",
                 arrowprops=dict(arrowstyle="->", color=GREY, lw=1))

    ax1.set_title("置信度阈值曲线：自动处理率与准确率的权衡",
                  fontsize=13, fontweight="bold", loc="left", pad=14)
    ax1.legend([l1, l2], ["自动处理率（左轴）", "自动处理准确率（右轴）"],
               loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_threshold.png", dpi=160)
    plt.close(fig)


def fig4_generalization_gap() -> None:
    data = json.loads((DATA_PROC / "model_comparison.json").read_text(encoding="utf-8"))
    best = data["best_model"]
    c = data["comparison"][best]
    ind = c["test"]["macro_f1"]
    cold = c.get("cold_start", {}).get("macro_f1", 0)

    names = ["主评测\n(同分布句式)", "冷启动\n(未见句式)"]
    vals = [ind, cold]

    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    bars = ax.bar(names, vals, color=[BLUE, ORANGE], width=0.45)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.035, f"{v:.3f}",
                ha="center", fontsize=13, color=INK, fontweight="bold")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("macro-F1")
    ax.set_title("同一个模型，两种评测协议下的表现",
                 fontsize=13, fontweight="bold", loc="left", pad=30)
    ax.text(0, 1.055, "主评测按句子随机切分；冷启动整组句式不进训练集",
            transform=ax.transAxes, fontsize=9, color="#667085")
    ax.annotate("", xy=(1, cold + 0.02), xytext=(1, ind - 0.01),
                arrowprops=dict(arrowstyle="<->", color="#D92D20", lw=1.6))
    ax.text(1.14, (ind + cold) / 2, f"落差 {(ind - cold) * 100:.0f}\n个百分点",
            color="#D92D20", fontsize=10, va="center", fontweight="bold",
            ha="left")
    ax.set_xlim(-0.6, 1.85)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_generalization_gap.png", dpi=160)
    plt.close(fig)


def fig5_per_class() -> None:
    rep = json.loads((DATA_PROC / "cold_classification_report.json").read_text(encoding="utf-8"))
    from .config import INTENTS
    rows = []
    for k, v in rep.items():
        if isinstance(v, dict) and k in INTENTS:
            rows.append((INTENTS[k], v["precision"], v["recall"], v["f1-score"]))
    df = pd.DataFrame(rows, columns=["意图", "精确率", "召回率", "F1"])
    df = df.sort_values("F1", ascending=True)

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    x = np.arange(len(df))
    w = 0.26
    ax.bar(x - w, df["精确率"], w, label="精确率", color=BLUE)
    ax.bar(x, df["召回率"], w, label="召回率", color=ORANGE)
    ax.bar(x + w, df["F1"], w, label="F1", color=GREY)
    for i, v in enumerate(df["F1"]):
        ax.text(i + w, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.5,
                color=INK, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(df["意图"], fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("分数")
    ax.set_title("逐意图表现（冷启动，未见句式）",
                 fontsize=13, fontweight="bold", loc="left", pad=30)
    ax.text(0, 1.055, "主评测下每一类都是 1.00，看不出差异；冷启动才暴露出哪类真正难学",
            transform=ax.transAxes, fontsize=9, color="#667085")
    ax.legend(loc="upper left", frameon=False, ncols=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_per_class.png", dpi=160)
    plt.close(fig)


def main() -> None:
    fig1_model_comparison()
    fig2_confusion()
    fig3_threshold()
    fig4_generalization_gap()
    fig5_per_class()
    for p in sorted(FIGURES.glob("*.png")):
        print(f"  {p.name}  {p.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
