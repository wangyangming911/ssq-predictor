# -*- coding: utf-8 -*-
"""
双色球预测与守号方案生成
- 预测未来 1 期：基于「全局频次 + 近期热度」加权打分，取 top6 红 + top1 蓝
- 守号方案：基于长期概率分布加权抽样生成 10 组（固定随机种子，可复现）
- 投注分配（10 元 = 5 注）：3 注当期预测 + 2 注守号最优组合
- 中奖期望：按双色球奖级结构精确计算（一等奖/二等奖取浮动参考值）
重要：预测仅为学习研究用途，不构成购彩建议；彩票为随机事件，命中率与随机无异。
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from itertools import combinations
from math import comb


def resource_base():
    """返回资源根目录：PyInstaller 打包后指向 sys._MEIPASS，否则为项目根目录。"""
    if getattr(sys, "frozen", False):
        return sys._MEIPASS
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


BASE_DIR = resource_base()
DATA_PATH = os.path.join(BASE_DIR, "data", "ssq_history.csv")
OUT_PATH = os.path.join(BASE_DIR, "reports", "prediction_results.json")

RED_N, BLUE_N = 33, 16
SEED = 2026


def load_data():
    df = pd.read_csv(DATA_PATH, dtype=str)
    df["红球"] = df["红球号码"].str.split(",").apply(lambda x: [int(n) for n in x])
    df["蓝球"] = df["蓝球号码"].astype(int)
    df["日期"] = pd.to_datetime(df["开奖日期"])
    return df


def red_matrix(df):
    m = np.zeros((len(df), RED_N), dtype=int)
    for i, r in enumerate(df["红球"]):
        for n in r:
            m[i, n - 1] = 1
    return m


def score_numbers(df):
    """红/蓝号码打分：全局频次 + 近期热度加权。"""
    rm = red_matrix(df)
    bm = np.eye(BLUE_N)[df["蓝球"].values - 1]
    n = len(df)
    red_freq = rm.sum(axis=0)
    blue_freq = bm.sum(axis=0)
    red_recent30 = rm[-30:].sum(axis=0)
    red_recent10 = rm[-10:].sum(axis=0)
    blue_recent30 = bm[-30:].sum(axis=0)
    red_score = red_freq + 0.6 * red_recent30 + 0.4 * red_recent10
    blue_score = blue_freq + 0.6 * blue_recent30
    return red_score, blue_score


def predict_next(df):
    red_score, blue_score = score_numbers(df)
    red6 = sorted((np.argsort(red_score)[::-1][:6] + 1).tolist())
    blue1 = int(np.argmax(blue_score)) + 1
    return red6, blue1, red_score, blue_score


def generate_shouhao(red_score, blue_score, k=10):
    """基于长期概率分布加权抽样生成 k 组守号（固定种子，可复现，去重）。"""
    rng = np.random.RandomState(SEED)
    red_p = red_score / red_score.sum()
    blue_p = blue_score / blue_score.sum()
    combos, seen = [], set()
    while len(combos) < k:
        red = sorted((rng.choice(RED_N, 6, replace=False, p=red_p) + 1).tolist())
        blue = int(rng.choice(BLUE_N, p=blue_p)) + 1
        key = (tuple(red), blue)
        if key not in seen:
            seen.add(key)
            combos.append((red, blue))
    return combos


def expected_value(jackpot=5_000_000, second=200_000):
    """双色球单注(2元)理论期望值。jackpot/second 为浮动奖参考值。"""
    tot = comb(33, 6) * 16  # 17721088
    p = {}
    p["6+1"] = 1 / tot
    p["6+0"] = 15 / tot
    p["5+1"] = comb(6, 5) * comb(27, 1) / tot
    p["5+0"] = comb(6, 5) * comb(27, 1) * 15 / tot
    p["4+1"] = comb(6, 4) * comb(27, 2) / tot
    p["4+0"] = comb(6, 4) * comb(27, 2) * 15 / tot
    p["3+1"] = comb(6, 3) * comb(27, 3) / tot
    p["2+1"] = comb(6, 2) * comb(27, 4) / tot
    p["1+1"] = comb(6, 1) * comb(27, 5) / tot
    p["0+1"] = comb(6, 0) * comb(27, 6) / tot
    prize = {
        "6+1": jackpot, "6+0": second, "5+1": 3000,
        "5+0": 200, "4+1": 200, "4+0": 10, "3+1": 10,
        "2+1": 5, "1+1": 5, "0+1": 5,
    }
    ev = sum(p[k] * prize[k] for k in prize)
    return ev, p, prize


def run():
    df = load_data()
    n = len(df)
    latest = df.iloc[-1]
    red6, blue1, red_score, blue_score = predict_next(df)
    shouhao = generate_shouhao(red_score, blue_score, k=10)
    ev, p, prize = expected_value()

    # 投注分配（10 元 = 5 注）
    bets = []
    # 3 注：当期预测（1 注原样 + 2 注微调）
    bets.append({"注": 1, "类型": "当期预测", "红球": red6, "蓝球": blue1})
    rng = np.random.RandomState(SEED + 1)
    for i in range(2):
        r = red6.copy()
        r[rng.randint(0, 6)] = int(rng.choice([x for x in range(1, 34) if x not in r]))
        r = sorted(r)
        b = blue1 if rng.rand() > 0.5 else int(rng.choice([x for x in range(1, 17) if x != blue1]))
        bets.append({"注": i + 2, "类型": "当期预测(微调)", "红球": r, "蓝球": b})
    # 2 注：守号最优 2 组
    for i in range(2):
        r, b = shouhao[i]
        bets.append({"注": 4 + i, "类型": "守号组合", "红球": list(r), "蓝球": b})

    result = {
        "数据条数": n,
        "最新期号": latest["期号"],
        "最新开奖日期": latest["开奖日期"],
        "预测下一期": {"红球": red6, "蓝球": blue1},
        "守号方案(10组)": [{"红球": list(r), "蓝球": b} for r, b in shouhao],
        "投注分配(10元5注)": bets,
        "中奖期望": {
            "单注期望(元)": round(ev, 4),
            "回报率": f"{ev / 2 * 100:.1f}%",
            "说明": "一等奖/二等奖按 500万/20万 浮动参考值估算；理论期望约为 1 元左右，长期回报率为负。",
            "各奖级概率": {k: f"{v:.3e}" for k, v in p.items()},
        },
        "免责声明": "本预测仅供学习研究，不构成购彩/投资建议；双色球为独立随机事件，模型命中率与随机无异。",
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"[预测] 下一期推荐：红 {', '.join(f'{x:02d}' for x in red6)}  蓝 {blue1:02d}")
    print(f"[预测] 守号 10 组已生成，投注分配 5 注已生成")
    print(f"[预测] 单注理论期望 {ev:.4f} 元，回报率 {ev/2*100:.1f}%")
    print(f"[预测] 结果 -> {OUT_PATH}")
    return result


if __name__ == "__main__":
    run()
