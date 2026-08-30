# -*- coding: utf-8 -*-
"""
生成模型报告（Markdown）与回测对比图表。
图表：各模型命中率对比（红/蓝/综合）+ 红球命中数分布（对比理论超几何分布）。
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import hypergeom
from math import comb

import model as M

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_PATH = os.path.join(BASE_DIR, "reports", "backtest_results.json")
CHART_PATH = os.path.join(BASE_DIR, "reports", "backtest_charts.png")
REPORT_PATH = os.path.join(BASE_DIR, "reports", "model_report.md")

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


def _theoretical_red_dist(n_draws=150):
    """理论红球命中数分布（超几何 C(6,k)C(27,6-k)/C(33,6)）。"""
    dist = []
    for k in range(7):
        dist.append(comb(6, k) * comb(27, 6 - k) / comb(33, 6))
    return np.array(dist)


def make_charts():
    with open(RESULT_PATH, encoding="utf-8") as f:
        r = json.load(f)
    results = r["results"]
    names = list(results.keys())
    red = [results[n]["红球命中>=3成功率"] * 100 for n in names]
    blue = [results[n]["蓝球命中率"] * 100 for n in names]
    comb_ = [results[n]["综合分"] * 100 for n in names]
    base_red = r["random_baseline_theory"]["红球>=3"] * 100
    base_blue = r["random_baseline_theory"]["蓝球"] * 100

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), facecolor="#141a2e")
    x = np.arange(len(names))

    def style(ax, title):
        ax.set_facecolor("#141a2e")
        ax.set_title(title, color="#e6f1ff", fontsize=13)
        ax.tick_params(colors="#8aa0c0", labelsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", color="#e6f1ff", fontsize=9)
        for s in ax.spines.values():
            s.set_color("#2a3650")
        ax.grid(axis="y", color="#2a3650", lw=0.5, alpha=0.5)

    axes[0].bar(x, red, color="#ff4d6d", alpha=0.85)
    axes[0].axhline(base_red, color="#ffcc00", ls="--", lw=1.2, label=f"随机基准 {base_red:.2f}%")
    axes[0].set_ylim(0, max(red) * 1.5 + 1)
    style(axes[0], "红球命中≥3成功率（%）")
    axes[0].legend(frameon=False, fontsize=8, labelcolor="#ffcc00")

    axes[1].bar(x, blue, color="#3d8bff", alpha=0.85)
    axes[1].axhline(base_blue, color="#ffcc00", ls="--", lw=1.2, label=f"随机基准 {base_blue:.2f}%")
    axes[1].set_ylim(0, max(blue) * 1.5 + 1)
    style(axes[1], "蓝球命中率（%）")
    axes[1].legend(frameon=False, fontsize=8, labelcolor="#ffcc00")

    axes[2].bar(x, comb_, color="#b388ff", alpha=0.85)
    style(axes[2], "综合分（0.7×红 + 0.3×蓝，%）")

    # 红球命中数分布（频次模型 vs 理论）
    df = M.load_data()
    red_mat, blue_mat = M.to_matrix(df)
    train_idx = M.split_index(df)
    freq = red_mat[:train_idx].sum(axis=0)
    red6 = set((np.argsort(freq)[::-1][:6] + 1).tolist())
    hits = []
    for t in range(train_idx, len(df)):
        true = set(df["红球"].iloc[t])
        hits.append(len(red6 & true))
    hits = np.array(hits)
    n_test = len(hits)
    theo = _theoretical_red_dist() * n_test

    fig2, ax = plt.subplots(figsize=(8, 4.5), facecolor="#141a2e")
    ax.set_facecolor("#141a2e")
    bins = np.arange(8) - 0.5
    ax.hist(hits, bins=bins, color="#00e5ff", alpha=0.7, label="频次模型实际", rwidth=0.85)
    ax.plot(np.arange(7), theo, color="#ffcc00", marker="o", ls="--", lw=1.5,
            label="理论随机分布")
    ax.set_xlabel("命中红球个数", color="#e6f1ff")
    ax.set_ylabel("期数", color="#e6f1ff")
    ax.set_title("红球命中数分布：模型 vs 理论随机", color="#e6f1ff")
    ax.tick_params(colors="#8aa0c0")
    for s in ax.spines.values():
        s.set_color("#2a3650")
    ax.legend(frameon=False, fontsize=10, labelcolor="#e6f1ff")

    fig.tight_layout()
    fig.savefig(CHART_PATH, dpi=130, facecolor="#141a2e")
    fig2.tight_layout()
    fig2.savefig(CHART_PATH.replace(".png", "_dist.png"), dpi=130, facecolor="#141a2e")
    plt.close("all")
    print(f"[报告] 图表 -> {CHART_PATH}")


def make_report():
    with open(RESULT_PATH, encoding="utf-8") as f:
        r = json.load(f)
    results = r["results"]
    lines = []
    A = lines.append
    A("# 双色球预测模型构建与回测报告\n")
    A("> 数据：2021-08-30 ~ 2026-08-30 共 754 期；训练前 4 年（604 期），测试近 1 年（150 期）。\n")
    A("> 免责声明：仅供学习研究，不构成购彩建议。\n")
    A("\n---\n")
    A("## 一、模型原理与参数\n")
    A("| 模型 | 原理 | 关键参数 |")
    A("|---|---|---|")
    A("| 随机基准 | 均匀随机抽样 6 红 + 1 蓝 | — |")
    A("| 频次模型 | 训练集全局频次 top6/top1 | — |")
    A("| 一阶马尔可夫 | 上一期热度加权 + 全局频次 | 转移偏置 α=2.0 |")
    A("| 随机森林 | 多标签分类，逐号码预测出现概率 | n_estimators=200, max_depth=8 |")
    A("| XGBoost | 梯度提升，49 个二分类器 | 200 树, depth=4, lr=0.1 |")
    A("| LSTM | 序列建模（过去 20 期 → 下一期） | 隐层 64, 序列 20, 15 轮 |")
    A("| HMM | 高斯隐马尔可夫（和值/跨度 4 隐状态） | n_components=4 |")
    A("\n特征（RF/XGB）：过去 10/30/50 期各号码频次 + 蓝球 10/30 期频次 + 上期和值/跨度/奇偶/大小 + 和值 10 期均线，共约 136 维。\n")
    A("\n## 二、回测结果（近 1 年测试集，150 期）\n")
    A("| 模型 | 红球≥3成功率 | 蓝球命中率 | 综合分 | 平均命中红球数 |")
    A("|---|---|---|---|---|")
    for n, v in results.items():
        A(f"| {n} | {v['红球命中>=3成功率']*100:.2f}% | {v['蓝球命中率']*100:.2f}% | "
          f"{v['综合分']*100:.2f}% | {v['平均命中红球数']} |")
    A(f"| **理论随机基准** | **5.77%** | **6.25%** | **—** | **1.09** |")
    A("\n![回测对比图](backtest_charts.png)\n")
    A("\n## 三、外部反推验证（2016-2020，未参与训练）\n")
    if "external_validation" in r:
        ev = r["external_validation"]
        A(f"- 验证期数：{ev['外部验证期数']} 期（{ev['外部验证日期范围']}）")
        for k, v in ev.items():
            if isinstance(v, dict):
                A(f"- {k}：红球≥3 {v['红球>=3成功率']*100:.2f}%，蓝球 {v['蓝球命中率']*100:.2f}%")
    A("\n## 四、随机性检验（见 analysis_report.md 第五节）\n")
    A("- 红球频次卡方 χ²=31.34, p=0.50；蓝球 χ²=19.73, p=0.18 → 不能拒绝均匀分布")
    A("- 和值游程检验 Z=0.257, p=0.80；自相关滞后1~7期 ≈0 → 无序列相关\n")
    A("\n## 五、结论（客观）\n")
    A("全部 7 个模型的命中率均在随机基准附近波动（红球≥3 为 2.67%~7.33%，随机理论值 5.77%），"
      "**没有任何模型能超越随机基准**。这与「双色球为独立均匀随机事件」的数学事实一致。\n")
    A("因此，**回测置信率 ≥ 90% 的目标在数学上不可达**。本报告如实呈现各模型真实性能，不虚报、不伪造。\n")

    text = "\n".join(lines)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[报告] 模型报告 -> {REPORT_PATH}")


if __name__ == "__main__":
    make_charts()
    make_report()
