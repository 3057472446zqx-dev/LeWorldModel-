"""
实验二 阶段三：MLP 非线性探针对照
=================================
与线性探针完全相同的数据/划分/标准化口径，只把探针换成小 MLP，
对照论文 Table 3 中 MLP 列（MSE≈0, r=1.000）。
输入 features.npz；输出 mlp_metrics.json / mlp_scatter.png / mlp_predictions.csv / mlp_train_log.json
"""
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr

OUT = Path(__file__).resolve().parent / "实验二_结果"
SEED = 42
TEST_FRAC = 0.2


def split_units(traj_ids, frac, seed):
    rng = np.random.default_rng(seed)
    uniq = np.unique(traj_ids); rng.shuffle(uniq)
    n_test = max(1, int(round(len(uniq) * frac)))
    test_u = set(uniq[:n_test].tolist())
    is_test = np.isin(traj_ids, list(test_u))
    return ~is_test, is_test, sorted(test_u)


def metrics(y_true, y_pred, ysd):
    return dict(
        pearson_r_x=float(pearsonr(y_true[:, 0], y_pred[:, 0]).statistic),
        pearson_r_y=float(pearsonr(y_true[:, 1], y_pred[:, 1]).statistic),
        pearson_r_all=float(pearsonr(y_true.ravel(), y_pred.ravel()).statistic),
        mse_pixel=float(np.mean((y_true - y_pred) ** 2)),
        mse_norm224=float(np.mean(((y_true - y_pred) / 224.0) ** 2)),
        mse_standardized=float(np.mean(((y_true - y_pred) / ysd) ** 2)),
    )


class MLP(nn.Module):
    def __init__(self, d=192, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))

    def forward(self, x):
        return self.net(x)


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    torch.set_num_threads(8)
    d = np.load(OUT / "features.npz")
    X = d["features"].astype(np.float32); y = d["positions"].astype(np.float32)
    traj = d["traj_ids"]

    tr_mask, te_mask, test_u = split_units(traj, TEST_FRAC, SEED)
    # 训练轨迹内再按轨迹切 20% 作验证（早停/选最佳）
    tr_traj = traj[tr_mask]
    vtr, vva, _ = split_units(tr_traj, 0.2, SEED + 1)
    idx_tr = np.flatnonzero(tr_mask)
    fit_idx, val_idx = idx_tr[vtr], idx_tr[vva]

    xmu = X[fit_idx].mean(0); xsd = X[fit_idx].std(0) + 1e-8
    ymu = y[fit_idx].mean(0); ysd = y[fit_idx].std(0) + 1e-8
    Xs = (X - xmu) / xsd
    ys = (y - ymu) / ysd

    Xt = torch.from_numpy(Xs); Yt = torch.from_numpy(ys)
    model = MLP(); opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.MSELoss()
    fit_t = torch.from_numpy(fit_idx); val_t = torch.from_numpy(val_idx)
    te_t = torch.from_numpy(np.flatnonzero(te_mask))

    best_val = float("inf"); best_state = None; log = []
    bs = 256; epochs = 120
    for ep in range(epochs):
        model.train()
        perm = fit_t[torch.randperm(len(fit_t))]
        tot = 0.0
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            opt.zero_grad()
            loss = lossf(model(Xt[b]), Yt[b])
            loss.backward(); opt.step()
            tot += float(loss.detach()) * len(b)
        model.eval()
        with torch.no_grad():
            vloss = float(lossf(model(Xt[val_t]), Yt[val_t]))
        log.append(dict(epoch=ep, train_mse_std=tot / len(fit_t), val_mse_std=vloss))
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pred_s = model(Xt[te_t]).numpy()
    pred = pred_s * ysd + ymu
    m = metrics(y[te_mask], pred, ysd)

    result = dict(timestamp=datetime.now().isoformat(timespec="seconds"), seed=SEED,
                  probe="MLP 192-256-256-2 ReLU", optimizer="Adam lr1e-3 wd1e-4",
                  epochs=epochs, best_val_mse_std=best_val,
                  n_train=int(len(fit_idx)), n_val=int(len(val_idx)), n_test=int(te_mask.sum()),
                  split_rule="same trajectory split as linear probe (seed42, 176/44)",
                  mlp_probe=m, paper_table3_lewm_mlp=dict(mse=0.000, pearson_r=1.000))
    (OUT / "mlp_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "mlp_train_log.json").write_text(json.dumps(log, ensure_ascii=False), encoding="utf-8")

    import csv
    with (OUT / "mlp_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["traj_id", "true_x", "true_y", "pred_x", "pred_y"])
        ti = traj[te_mask]
        for k in range(len(ti)):
            w.writerow([int(ti[k]), y[te_mask][k, 0], y[te_mask][k, 1], pred[k, 0], pred[k, 1]])

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for i, (ax, name) in enumerate(zip(axes, ["x", "y"])):
        t = y[te_mask][:, i]; p = pred[:, i]; r = pearsonr(t, p).statistic
        ax.scatter(t, p, s=6, alpha=0.3, c="#0F6E56")
        lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.2)
        ax.set_xlabel(f"真实 {name}（像素）"); ax.set_ylabel(f"预测 {name}（像素）")
        ax.set_title(f"{name} 轴  Pearson r = {r:.4f}"); ax.set_aspect("equal", adjustable="box")
    fig.suptitle(f"实验二 MLP 非线性探针（测试集 n={int(te_mask.sum())}，按轨迹划分）")
    fig.tight_layout(); fig.savefig(OUT / "mlp_scatter.png", dpi=150); plt.close(fig)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
