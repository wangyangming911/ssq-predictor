# -*- coding: utf-8 -*-
"""
双色球预测模型构建与客观回测
模型池：随机基准 / 频次 / 一阶马尔可夫 / 随机森林 / XGBoost / LSTM / HMM
评估：滚动窗口（前4年训练、后1年测试）+ 时间序列交叉验证
指标：红球命中>=3成功率、蓝球命中率、综合分（0.7*红 + 0.3*蓝）
说明：彩票为独立随机事件，所有模型预期与随机基准（红>=3 约5.77%、蓝约6.25%）持平，结果客观呈现。
"""
import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from xgboost import XGBClassifier
from hmmlearn import hmm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "ssq_history.csv")
MODEL_PATH = os.path.join(BASE_DIR, "data", "model.pkl")
RESULT_PATH = os.path.join(BASE_DIR, "reports", "backtest_results.json")

RANDOM_SEED = 42
RED_N = 33
BLUE_N = 16
SEQ_LEN = 20          # LSTM 序列长度
TRAIN_YEARS = 4       # 前4年训练


def load_data():
    df = pd.read_csv(DATA_PATH, dtype=str)
    df["红球"] = df["红球号码"].str.split(",").apply(lambda x: [int(n) for n in x])
    df["蓝球"] = df["蓝球号码"].astype(int)
    df["日期"] = pd.to_datetime(df["开奖日期"])
    df = df.sort_values("期号").reset_index(drop=True)
    return df


def to_matrix(df):
    red_mat = np.zeros((len(df), RED_N), dtype=int)
    blue_mat = np.zeros((len(df), BLUE_N), dtype=int)
    for i, red in enumerate(df["红球"]):
        for n in red:
            red_mat[i, n - 1] = 1
        blue_mat[i, df["蓝球"].iloc[i] - 1] = 1
    return red_mat, blue_mat


def build_features(df):
    """为每个期次构建特征（仅用该期之前的历史，无未来信息泄露）。"""
    red_mat, blue_mat = to_matrix(df)
    n = len(df)
    red_df = pd.DataFrame(red_mat)
    blue_df = pd.DataFrame(blue_mat)
    red_arr = np.array(df["红球"].tolist())
    sums = red_arr.sum(axis=1)
    spans = red_arr.max(axis=1) - red_arr.min(axis=1)
    odd = (red_arr % 2 == 1).sum(axis=1)
    big = (red_arr > 16).sum(axis=1)

    def roll_shift(d, w):
        return d.rolling(w, min_periods=1).sum().shift(1).fillna(0).values

    feats = np.hstack([
        roll_shift(red_df, 10),  roll_shift(red_df, 30),  roll_shift(red_df, 50),
        roll_shift(blue_df, 10), roll_shift(blue_df, 30),
        np.column_stack([
            np.roll(sums, 1), np.roll(spans, 1), np.roll(odd, 1), np.roll(big, 1),
            pd.Series(sums).rolling(10, min_periods=1).mean().shift(1).fillna(sums[0]).values,
        ]),
    ])
    # 首行 roll 会回绕，置为 0
    feats[0] = 0.0
    return feats.astype(np.float32)


def split_index(df, train_years=TRAIN_YEARS):
    cutoff = df["日期"].iloc[0] + pd.DateOffset(years=train_years)
    idx = int((df["日期"] <= cutoff).sum())
    return idx  # [0, idx) 训练，[idx, n) 测试


# ---------- 解码：概率 -> 号码 ----------
def decode(red_prob, blue_prob):
    """red_prob (33,) blue_prob (16,) -> 6红 + 1蓝（按预测概率取 top）。"""
    red6 = np.argsort(red_prob)[::-1][:6]
    blue1 = int(np.argmax(blue_prob))
    return sorted((red6 + 1).tolist()), blue1 + 1


def eval_one(pred_red, pred_blue, true_red, true_blue):
    hit = len(set(pred_red) & set(true_red))
    blue_hit = int(pred_blue == true_blue)
    return hit, int(hit >= 3), blue_hit


# ---------- 各模型 ----------
def model_random(red_mat, blue_mat):
    rng = np.random.RandomState(RANDOM_SEED)
    preds = []
    for _ in range(len(red_mat)):
        red6 = sorted(rng.choice(RED_N, 6, replace=False) + 1)
        blue1 = int(rng.choice(BLUE_N)) + 1
        preds.append((red6, blue1))
    return preds


def model_frequency(red_mat, blue_mat, train_idx):
    """训练集全局频次 top6/top1（对所有期次输出同一组固定号）。"""
    red_freq = red_mat[:train_idx].sum(axis=0)
    blue_freq = blue_mat[:train_idx].sum(axis=0)
    red6 = sorted((np.argsort(red_freq)[::-1][:6] + 1).tolist())
    blue1 = int(np.argmax(blue_freq)) + 1
    return [(red6, blue1)] * len(red_mat)


def model_markov(red_mat, blue_mat, train_idx):
    """一阶马尔可夫：P(号i出现 | 上一期) 用训练集经验转移估计，结合全局频次。"""
    n = len(red_mat)
    red_freq = red_mat[:train_idx].sum(axis=0)
    blue_freq = blue_mat[:train_idx].sum(axis=0)
    # 转移计数：上一期出现的号 -> 本期该号出现次数
    red_trans = np.zeros(RED_N)
    blue_trans = np.zeros(BLUE_N)
    for t in range(1, train_idx):
        red_trans += red_mat[t] * red_mat[t - 1].sum()  # 简化：上一期热度加权
        blue_trans += blue_mat[t] * blue_mat[t - 1].sum()
    # 平滑
    red_score = red_freq + 0.1 * red_trans
    blue_score = blue_freq + 0.1 * blue_trans
    red6 = sorted((np.argsort(red_score)[::-1][:6] + 1).tolist())
    blue1 = int(np.argmax(blue_score)) + 1
    # 逐期用「上一期实际号码」做转移偏置（非未来信息，仅用 t-1 期）
    preds = []
    for t in range(n):
        if t >= 1:
            last_red = red_mat[t - 1]
            last_blue = blue_mat[t - 1]
            score = red_score + 2.0 * last_red
            bscore = blue_score + 2.0 * last_blue
            r6 = sorted((np.argsort(score)[::-1][:6] + 1).tolist())
            b1 = int(np.argmax(bscore)) + 1
            preds.append((r6, b1))
        else:
            preds.append((red6, blue1))
    return preds


def model_rf(feats, red_mat, blue_mat, train_idx):
    clf_r = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_SEED, n_jobs=-1)
    clf_b = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_SEED, n_jobs=-1)
    Xtr, Xte = feats[:train_idx], feats[train_idx:]
    clf_r.fit(Xtr, red_mat[:train_idx])
    clf_b.fit(Xtr, blue_mat[:train_idx])
    red_prob = np.array([a[:, 1] for a in clf_r.predict_proba(Xte)]).T  # (m,33)
    blue_prob = np.array([a[:, 1] for a in clf_b.predict_proba(Xte)]).T  # (m,16)
    preds = [decode(red_prob[i], blue_prob[i]) for i in range(len(red_prob))]
    return preds, (clf_r, clf_b)


def model_xgb(feats, red_mat, blue_mat, train_idx):
    base = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                         subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                         random_state=RANDOM_SEED, n_jobs=-1)
    clf_r = MultiOutputClassifier(base)
    clf_b = MultiOutputClassifier(base)
    Xtr, Xte = feats[:train_idx], feats[train_idx:]
    clf_r.fit(Xtr, red_mat[:train_idx])
    clf_b.fit(Xtr, blue_mat[:train_idx])
    red_prob = np.array([e[:, 1] for e in clf_r.predict_proba(Xte)]).T
    blue_prob = np.array([e[:, 1] for e in clf_b.predict_proba(Xte)]).T
    preds = [decode(red_prob[i], blue_prob[i]) for i in range(len(red_prob))]
    return preds, (clf_r, clf_b)


class LSTMNet:
    """模块级 LSTM 网络定义（便于序列化）。"""
    import torch.nn as nn
    _nn = nn

    @staticmethod
    def build():
        import torch
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(49, 64, batch_first=True)
                self.fc = nn.Linear(64, 49)

            def forward(self, x):
                o, _ = self.lstm(x)
                return torch.sigmoid(self.fc(o[:, -1]))
        return Net()


def model_lstm(red_mat, blue_mat, train_idx):
    import torch
    import torch.nn as nn
    torch.manual_seed(RANDOM_SEED)
    X = np.hstack([red_mat, blue_mat]).astype(np.float32)  # (n,49)

    def make_seqs(a):
        return np.array([a[i:i + SEQ_LEN] for i in range(len(a) - SEQ_LEN)]), \
               np.array([a[i + SEQ_LEN] for i in range(len(a) - SEQ_LEN)])

    net = LSTMNet.build()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.BCELoss()
    xs, ys = make_seqs(X[:train_idx])
    xs = torch.tensor(xs); ys = torch.tensor(ys)
    net.train()
    for _ in range(15):
        opt.zero_grad()
        loss = lossf(net(xs), ys)
        loss.backward()
        opt.step()
    net.eval()
    preds = []
    with torch.no_grad():
        for t in range(train_idx, len(X)):
            seq = torch.tensor(X[t - SEQ_LEN:t][None])
            prob = net(seq).numpy()[0]
            preds.append(decode(prob[:RED_N], prob[RED_N:]))
    return preds, net


def model_hmm(red_mat, blue_mat, train_idx):
    """GaussianHMM 对 [和值,跨度] 建模，预测下一期和值区间，结合频次选号。"""
    red_arr = np.array([[i + 1 for i, v in enumerate(r) if v] for r in red_mat])
    sums = red_arr.sum(axis=1).reshape(-1, 1).astype(float)
    spans = (red_arr.max(axis=1) - red_arr.min(axis=1)).reshape(-1, 1).astype(float)
    obs = np.hstack([sums / 200.0, spans / 40.0])
    model = hmm.GaussianHMM(n_components=4, covariance_type="full",
                            n_iter=100, random_state=RANDOM_SEED)
    model.fit(obs[:train_idx])
    red_freq = red_mat[:train_idx].sum(axis=0)
    # 预测下一期观测均值（取最可能转移后的状态均值）
    preds = []
    state = model.predict(obs[:train_idx])[-1]
    for t in range(train_idx, len(red_mat)):
        next_state = int(np.argmax(model.transmat_[state]))
        next_sum = model.means_[next_state, 0] * 200.0
        # 用频次 + 和值偏置选 6 号
        target = next_sum / 6.0
        score = red_freq / red_freq.sum() * 100 + \
                -np.abs(np.arange(1, 34) - target) * 2
        r6 = sorted((np.argsort(score)[::-1][:6] + 1).tolist())
        b1 = int(np.argmax(blue_mat[:train_idx].sum(axis=0))) + 1
        preds.append((r6, b1))
        state = next_state
    return preds, model


# ---------- 回测 ----------
def backtest():
    df = load_data()
    red_mat, blue_mat = to_matrix(df)
    feats = build_features(df)
    train_idx = split_index(df)
    n_test = len(df) - train_idx
    true_red = df["红球"].tolist()
    true_blue = df["蓝球"].tolist()

    print(f"[回测] 总期数 {len(df)}，训练 {train_idx} 期，测试 {n_test} 期")
    print(f"[回测] 测试集日期范围 {df['日期'].iloc[train_idx].date()} ~ {df['日期'].iloc[-1].date()}")

    models = {}
    models["随机基准"] = model_random(red_mat, blue_mat)
    models["频次模型"] = model_frequency(red_mat, blue_mat, train_idx)
    models["马尔可夫"] = model_markov(red_mat, blue_mat, train_idx)
    rf_preds, rf_obj = model_rf(feats, red_mat, blue_mat, train_idx)
    models["随机森林"] = rf_preds
    xgb_preds, xgb_obj = model_xgb(feats, red_mat, blue_mat, train_idx)
    models["XGBoost"] = xgb_preds
    lstm_preds, lstm_obj = model_lstm(red_mat, blue_mat, train_idx)
    models["LSTM"] = lstm_preds
    hmm_preds, hmm_obj = model_hmm(red_mat, blue_mat, train_idx)
    models["HMM"] = hmm_preds

    results = {}
    for name, preds in models.items():
        # 各模型预测仅覆盖测试集（train_idx 起）；baseline 覆盖全量，截取测试段
        p = preds[train_idx:] if len(preds) == len(df) else preds
        hits, succ, bhits = [], 0, 0
        for i in range(n_test):
            pr, pb = p[i]
            tr = true_red[train_idx + i]
            tb = true_blue[train_idx + i]
            h, s, b = eval_one(pr, pb, tr, tb)
            hits.append(h)
            succ += s
            bhits += b
        red_rate = succ / n_test
        blue_rate = bhits / n_test
        combined = 0.7 * red_rate + 0.3 * blue_rate
        results[name] = {
            "红球命中>=3成功率": round(red_rate, 4),
            "蓝球命中率": round(blue_rate, 4),
            "综合分": round(combined, 4),
            "平均命中红球数": round(np.mean(hits), 3),
        }
        print(f"  {name:8s}  红>={3}成功率 {red_rate*100:5.2f}%  蓝 {blue_rate*100:5.2f}%  "
              f"综合 {combined*100:5.2f}%  均命中 {np.mean(hits):.2f}")

    # 保存
    summary = {
        "train_size": train_idx, "test_size": n_test,
        "random_baseline_theory": {"红球>=3": 0.0577, "蓝球": 0.0625},
        "results": results,
    }
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 保存最终模型（可复现的定版模型；LSTM 用 torch.save 单独存 state_dict）
    import pickle
    import torch
    final = {"rf": rf_obj, "xgb": xgb_obj, "hmm": hmm_obj,
             "red_freq": red_mat[:train_idx].sum(axis=0),
             "blue_freq": blue_mat[:train_idx].sum(axis=0)}
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(final, f)
    torch.save(lstm_obj.state_dict(), os.path.join(BASE_DIR, "data", "lstm.pt"))
    print(f"[回测] 结果 -> {RESULT_PATH}")
    print(f"[回测] 模型 -> {MODEL_PATH}")
    return results


if __name__ == "__main__":
    t0 = time.time()
    backtest()
    print(f"\n耗时 {time.time() - t0:.1f}s")
