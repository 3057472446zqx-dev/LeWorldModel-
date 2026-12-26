# audit/ 审计与复跑产物索引

本目录是 2026-12-23 对实验二修正版进行独立抽查 + 本地复跑的全部可复查证据。

| 路径 | 内容 |
|---|---|
| `实验二修正版_抽查结论.md` | 完整审计报告（通过项清单、数字对照、MLP 种子敏感性、原版存档问题、措辞建议） |
| `复跑对照表.csv` | 包内指标 / 独立复算 / 本地复跑逐项对照 |
| `audit_findings.json` | 独立复算与切分审计明细（哈希、重拆分、重叠、逐项指标） |
| `torch_verify.json` | 投影头重放（逐位相等）与 MLP 重放（max diff 0.0） |
| `official_checkpoint_verify.json` | 官方 `weights.pt` SHA-256 与 `projector.*` 逐元素比对（792,768 参数） |
| `cache_cls_spotcheck_first_round.json` | 用官方权重 + HF ViT 独立复验 3 帧缓存 CLS（第一轮 source） |
| `mlp_seed_sensitivity.json` | 本机 seed 0/1/42/43/44 的 MLP 敏感性扫描 |
| `repeat_results/` | 本机重新训练的输出摘要：`corrected_metrics.json`、`split_audit.json`、`mlp_train_log.json`、`test_predictions.csv`、`run_stdout.txt` |

复现审计的轻量自检（无需 torch）：

```bash
pip install -r requirements-ci.txt
python tools/smoke_check.py
```

## 审计结论速览

- 原版输入包 SHA-256、校正版包内全部资源、官方 `weights.pt` SHA-256 全部核对一致。
- 重划分后 64/16/20 episode → 11,833/3,968/3,427 帧；任意两组 episode 重叠 = 0，原始 CLS 与投影特征精确重复哈希重叠 = 0。
- 独立复算与 `corrected_metrics.json` 最大绝对差 ≤ 5.6e-16；保存模型重放与 `test_predictions.csv` 完全一致。
- Linear/Ridge/Mean 本地重训与包内一致（<1e-12）；MLP 对 seed/torch 版本敏感（r 0.99936–0.99960，RMSE 1.70–2.13 px）。
- ⚠️ 原版输入包 `predictions.csv` 实为 MLP 预测（与 `mlp_predictions.csv` 字节相同）；原版 Ridge 指标可由原版 stage2 重跑复现（r=0.996789，RMSE=4.076 px），修正版不受影响。
