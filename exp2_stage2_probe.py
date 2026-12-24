"""
实验二 阶段二：按轨迹划分 + 岭回归线性探针 + 评估
=================================================
输入：实验二_结果/features.npz
- 按轨迹(traj_id)整条划分 train/test，杜绝相邻帧泄漏
- 训练集内按轨迹 5 折 CV 选岭回归正则强度 λ
- 测试集评估 MSE(像素/归一化/标准化三尺度) 与 Pearson r
- 均值基线对照，真实vs预测散点图
输出：metrics.json, run_log.json, split_record.json, predictions.csv, scatter.png
"""
import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from scipy.stats import pearsonr

OUT = Path(__file__).resolve().parent / "实验二_结果"
SEED = 42
TEST_FRAC = 0.2
LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0]


def ridge_fit(X, y, lam):
    Xb = np.concatenate([X, np.ones((X.shape[0], 1))], 1)
    d = Xb.shape[1]
    A = Xb.T @ Xb + lam * np.eye(d)
    A[-1, -1] -= lam  # 偏置不正则
    return np.linalg.solve(A, Xb.T @ y)


def ridge_pred(W, X):
    Xb = np.concatenate([X, np.ones((X.shape[0], 1))], 1)
    return Xb @ W


def split_units(traj_ids, frac, seed):
    rng = np.random.default_rng(seed)
    uniq = np.unique(traj_ids)
    rng.shuffle(uniq)
    n_test = max(1, int(round(len(uniq) * frac)))
    test_u = set(uniq[:n_test].tolist())
    is_test = np.isin(traj_ids, list(test_u))
    return ~is_test, is_test, sorted(test_u)


def cv_select_lambda(X, y, traj, seed=SEED):
    """训练集内按轨迹 5 折 CV 选 λ。"""
    uniq = np.unique(traj)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    folds = np.array_split(uniq, 5)
    scores = {lam: [] for lam in LAMBDAS}
    for f in folds:
        va = np.isin(traj, f)
        tr = ~va
        for lam in LAMBDAS:
            W = ridge_fit(X[tr], y[tr], lam)
            p = ridge_pred(W, X[va])
            scores[lam].append(float(np.mean((y[va] - p) ** 2)))
    mean = {lam: float(np.mean(v)) for lam, v in scores.items()}
    best = min(mean, key=mean.get)
    return best, mean


def metrics(y_true, y_pred):
    out = {}
    out["pearson_r_x"] = float(pearsonr(y_true[:, 0], y_pred[:, 0]).statistic)
    out["pearson_r_y"] = float(pearsonr(y_true[:, 1], y_pred[:, 1]).statistic)
    out["pearson_r_all"] = float(pearsonr(y_true.ravel(), y_pred.ravel()).statistic)
    out["mse_pixel"] = float(np.mean((y_true - y_pred) ** 2))
    out["mse_norm224"] = float(np.mean(((y_true - y_pred) / 224.0) ** 2))
    return out


def main():
    d = np.load(OUT / "features.npz")
    X = d["features"].astype(np.float64)
    y = d["positions"].astype(np.float64)
    traj = d["traj_ids"]
    ep = d["episode_ids"]

    # 标准化特征（仅用训练集统计），提升岭回归数值稳定性
    tr_mask, te_mask, test_u = split_units(traj, TEST_FRAC, SEED)
    mu = X[tr_mask].mean(0)
    sd = X[tr_mask].std(0) + 1e-8
    Xs = (X - mu) / sd

    best_lam, cv_scores = cv_select_lambda(Xs[tr_mask], y[tr_mask], traj[tr_mask])
    W = ridge_fit(Xs[tr_mask], y[tr_mask], best_lam)
    pred = ridge_pred(W, Xs[te_mask])
    m = metrics(y[te_mask], pred)

    # 均值基线（训练集位置均值）
    base = np.tile(y[tr_mask].mean(0), (te_mask.sum(), 1))
    m_base = metrics(y[te_mask], base)

    # 标准化坐标尺度 MSE（用训练集 y 的均值/方差）
    ymu = y[tr_mask].mean(0); ysd = y[tr_mask].std(0) + 1e-8
    m["mse_standardized"] = float(np.mean(((y[te_mask] - pred) / ysd) ** 2))

    result = dict(
        timestamp=datetime.now().isoformat(timespec="seconds"),
        seed=SEED, test_frac=TEST_FRAC, split_rule="split by trajectory unit (no frame leakage)",
        n_total=int(len(X)), n_train=int(tr_mask.sum()), n_test=int(te_mask.sum()),
        n_traj_total=int(len(np.unique(traj))), n_traj_train=int(len(np.unique(traj[tr_mask]))),
        n_traj_test=int(len(test_u)), feature_dim=int(X.shape[1]),
        ridge_lambda_selected=best_lam, ridge_cv_mse_pixel=cv_scores,
        linear_probe=m, mean_baseline=m_base,
        paper_table3_lewm_linear=dict(mse=0.008, mse_std=0.018, pearson_r=0.996),
        feature_standardized="train-set mean/std",
    )
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
            return None
        return o
    result = clean(result)
    (OUT / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # 划分记录
    meta = json.loads((OUT / "data_meta.json").read_text(encoding="utf-8"))
    split_rec = [dict(**mm, split=("test" if mm["traj_id"] in test_u else "train")) for mm in meta]
    (OUT / "split_record.json").write_text(json.dumps(split_rec, ensure_ascii=False, indent=2), encoding="utf-8")

    # 预测明细 CSV
    import csv
    with (OUT / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["traj_id", "episode_idx", "true_x", "true_y", "pred_x", "pred_y", "err_x", "err_y"])
        ti = traj[te_mask]; ei = ep[te_mask]
        for k in range(len(ti)):
            w.writerow([int(ti[k]), int(ei[k]), y[te_mask][k, 0], y[te_mask][k, 1],
                        pred[k, 0], pred[k, 1], pred[k, 0] - y[te_mask][k, 0], pred[k, 1] - y[te_mask][k, 1]])

    # 散点图
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for i, (ax, name) in enumerate(zip(axes, ["x", "y"])):
        t = y[te_mask][:, i]; p = pred[:, i]
        r = pearsonr(t, p).statistic
        ax.scatter(t, p, s=6, alpha=0.3, c="#185FA5")
        lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.2)
        ax.set_xlabel(f"真实 {name}（像素）"); ax.set_ylabel(f"预测 {name}（像素）")
        ax.set_title(f"{name} 轴  Pearson r = {r:.4f}")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle(f"实验二 线性探针位置预测（测试集 n={int(te_mask.sum())}，按轨迹划分，λ={best_lam}）")
    fig.tight_layout()
    fig.savefig(OUT / "scatter.png", dpi=150)
    plt.close(fig)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
