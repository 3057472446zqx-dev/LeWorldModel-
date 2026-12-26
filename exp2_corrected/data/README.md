# data/ 说明

| 文件 | 大小 | SHA-256 | 说明 |
|---|---|---|---|
| `原版实验二_输入.zip` | 14,029,290 B | `0924c394ee9f47af069bfb205e03a27b6ecd42e5b2207f1cdb1183e46feeb46c` | 组员原版实验二输入包：`features.npz`（19,614×192 float32 CLS 缓存、positions、traj_ids、episode_ids）、`data_meta.json`、`split_record.json`（原版按轨迹划分）、原版 `metrics.json` / `mlp_metrics.json` 等 |

## 关于 CLS 特征

- 特征不是官方 Hugging Face `ViTModel` 直接提取，而是组员按 HF ViT-Tiny 结构用纯 PyTorch 复现、严格加载官方 `encoder.*` 权重（5,501,376 参数）后提取的 CLS（192 维）。原版提取代码见 `原版实验二_输入.zip` 内 `exp2_stage1_features.py`。
- 修正版对所有 19,614 条缓存 CLS **应用官方投影头**（`results/projector_weights.pt`，来自官方 `weights.pt` 的 `projector.*` 9 个键）。
- 包内 9 帧抽样核验记录见 `results/cache_validation.json`：min cosine `0.99999982`，max abs diff `9.82e-05`，标签严格对齐；审计时独立复验了其中“第一轮”来源的 3 帧（见 `audit/cache_cls_spotcheck_first_round.json`）。

## 未随仓库分发的大文件

- **完整官方权重 `weights.pt`**（72,290,849 B，SHA-256 `566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd`）：
  <https://huggingface.co/quentinll/lewm-tworooms/resolve/main/weights.pt>
  仓库仅保留从该权重提取的 `results/projector_weights.pt`（与官方 `projector.*` 逐元素相同）。
- 官方数据/权重主页：<https://huggingface.co/quentinll/lewm-tworooms>
