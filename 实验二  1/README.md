# 实验二：LeWorldModel 潜在表示的位置预测探针

机器学习 I 期末大作业 · 实验二（D 号任务）。冻结官方 LeWM 编码器，用**线性探针（岭回归）**与
**MLP 非线性探针**从 192 维潜在表示预测智能体真实位置 (x, y)，在**按轨迹隔离**的测试集上评估
MSE 与 Pearson r。对应论文 §5.1 / 附录 F.2 / Table 3。

> 论文：Maes et al. (2026) *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*, arXiv:2603.19312v2

## 结果（测试集 n=3896，按轨迹划分 176/44，种子 42）

| 探针 | Pearson r | MSE(像素) | MSE(标准化) | 论文 Table 3 |
|---|---|---|---|---|
| 线性（岭回归 λ=0.1） | **0.9968** | 16.62 | 0.00456 | r 0.996 / MSE 0.008±0.018 |
| MLP（192-256-256-2） | **0.99993** | 0.397 | 0.000113 | r 1.000 / MSE ≈0 |
| 均值基线 | ≈0.107 | 2837 | — | — |

结论：位置信息可被简单线性模型高精度恢复（r≈0.997），非线性探针进一步逼近完美（r≈0.9999），
二者均远超均值基线，且与论文 Table 3 高度一致。

## 目录结构

```
exp2_stage1_features.py   # 提特征：加载冻结ViT-Tiny，对真实画面取[CLS]192维
exp2_stage2_probe.py      # 线性探针：按轨迹划分+岭回归+CV选λ+评估+散点图
exp2_stage3_mlp.py        # MLP非线性探针对照
实验二_结果/               # 指标、图、预测明细、划分记录、环境、日志、复现说明
```

## 复现步骤

1. 准备官方权重 `weights.pt`（SHA256 `566f2236…`）与 B 同学实验一的三个原始证据 ZIP。
   - 权重：https://huggingface.co/quentinll/lewm-tworooms
   - 画面+坐标来自 ZIP 内 `frames` 与 `trajectory` 逐帧对齐（220 轨迹 / 19614 帧），**无需下载 3.43GB 数据集**。
2. 修改 `exp2_stage1_features.py` 顶部的 `WEIGHTS` 与 `B_DIR` 两个路径为本机实际位置。
3. 依次运行：
   ```bash
   python exp2_stage1_features.py   # 约16分钟(CPU)，生成 实验二_结果/features.npz
   python exp2_stage2_probe.py      # 线性探针，数秒
   python exp2_stage3_mlp.py        # MLP探针，约1分钟
   ```

## 环境

Python 3.13 / PyTorch 2.15 (CPU) / numpy / scipy / matplotlib。编码器为纯 PyTorch 复现的标准
HF ViT-Tiny，从 `weights.pt` strict 加载（5,501,376 参数），无需 stable-worldmodel/stable-pretraining。

## 关键设置与可核验性

- 随机种子 42；按轨迹整条划分，杜绝相邻帧泄漏；特征用训练集均值/方差标准化。
- 岭回归 λ 由训练集内按轨迹 5 折 CV 选出；MLP 用训练轨迹内验证集早停选最佳。
- 权重哈希、环境版本、运行命令见 `实验二_结果/environment.json`；逐帧预测见 `predictions.csv`。

## 局限（如实）

帧取自 B 的规划评估轨迹（有偏采样），非论文离线数据集均匀采样；坐标归一化口径与论文附录
未完全公开的细节可能不同。故 MSE 需同尺度比较，Pearson r 可直接对标。详见 `实验二_结果/复现说明_RUN.txt`。

## 说明

本仓库为实验代码与真实运行产物。大型权重/数据/中间特征（`features.npz`）不纳入版本控制，
按上述步骤可重新生成。AI 辅助范围与个人贡献按课程要求如实记录。
