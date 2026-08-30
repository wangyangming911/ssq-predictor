# -*- coding: utf-8 -*-
"""
外部反推验证：用 2021-2025 训练的模型，在完全未参与训练的 2016-2020 数据上验证。
目的：检验模型是否过拟合、以及在不同时期是否依然保持「≈随机」性能。
"""
import os
import json
import pickle
import numpy as np
import pandas as pd

import model as M

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "data", "model.pkl")
EXT_CSV = os.path.join(BASE_DIR, "data", "ssq_history_2016_2020.csv")
RESULT_PATH = os.path.join(BASE_DIR, "reports", "backtest_results.json")


def load_ext_df():
    df = pd.read_csv(EXT_CSV, dtype=str)
    df["红球"] = df["红球号码"].str.split(",").apply(lambda x: [int(n) for n in x])
    df["蓝球"] = df["蓝球号码"].astype(int)
    df["日期"] = pd.to_datetime(df["开奖日期"])
    df = df.sort_values("期号").reset_index(drop=True)
    return df


def run():
    df = load_ext_df()
    red_mat, blue_mat = M.to_matrix(df)
    feats = M.build_features(df)
    true_red = df["红球"].tolist()
    true_blue = df["蓝球"].tolist()
    n = len(df)

    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    rf_r, rf_b = bundle["rf"]
    red_freq = bundle["red_freq"]
    blue_freq = bundle["blue_freq"]

    # 频次模型（训练集全局频次固定号）
    freq_red6 = sorted((np.argsort(red_freq)[::-1][:6] + 1).tolist())
    freq_blue1 = int(np.argmax(blue_freq)) + 1

    # 随机森林
    red_prob = np.array([a[:, 1] for a in rf_r.predict_proba(feats)]).T
    blue_prob = np.array([a[:, 1] for a in rf_b.predict_proba(feats)]).T

    def evald(pred_red, pred_blue):
        succ = bh = 0
        hits = []
        for i in range(n):
            h, s, b = M.eval_one(pred_red[i], pred_blue[i], true_red[i], true_blue[i])
            hits.append(h); succ += s; bh += b
        return succ / n, bh / n, np.mean(hits)

    freq_pred = [(freq_red6, freq_blue1)] * n
    r1, b1, m1 = evald([p[0] for p in freq_pred], [p[1] for p in freq_pred])
    rf_preds = [M.decode(red_prob[i], blue_prob[i]) for i in range(n)]
    r2, b2, m2 = evald([p[0] for p in rf_preds], [p[1] for p in rf_preds])

    ext = {
        "外部验证期数": n,
        "外部验证日期范围": f"{df['日期'].iloc[0].date()} ~ {df['日期'].iloc[-1].date()}",
        "频次模型": {"红球>=3成功率": round(r1, 4), "蓝球命中率": round(b1, 4), "平均命中红球数": round(m1, 3)},
        "随机森林": {"红球>=3成功率": round(r2, 4), "蓝球命中率": round(b2, 4), "平均命中红球数": round(m2, 3)},
    }
    print("[外部验证] 2016-2020 数据结果：")
    print(f"  频次模型  红>={3} {r1*100:5.2f}%  蓝 {b1*100:5.2f}%  均命中 {m1:.2f}")
    print(f"  随机森林  红>={3} {r2*100:5.2f}%  蓝 {b2*100:5.2f}%  均命中 {m2:.2f}")

    # 写回主结果文件
    if os.path.exists(RESULT_PATH):
        with open(RESULT_PATH, encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = {}
    summary["external_validation"] = ext
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[外部验证] 结果已合并 -> {RESULT_PATH}")
    return ext


if __name__ == "__main__":
    run()
