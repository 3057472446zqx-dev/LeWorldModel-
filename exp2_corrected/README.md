# LeWorldModel 实验二：TwoRoom 位置探针复现（修正版）

<!-- 推送到 GitHub 后，把下面 badge 和 README 正文中的 OWNER 替换为你的 GitHub 用户名/组织名 -->
[![smoke-audit](https://github.com/OWNER/lewm-exp2-position-probe/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/lewm-exp2-position-probe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB.svg)](https://www.python.org/)

> **机器学习 I 期末大作业 · 实验二（Table 3 / Appendix F.2）**
> 论文：Maes, Le Lidec, Scieur, LeCun, Balestriero. **LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels**. arXiv:2603.19312v2, 2026.
> 官方实现：[`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm) @ `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac` · 官方权重/配置：[`quentinll/lewm-tworooms`](https://huggingface.co/quentinll/lewm-tworooms)

本仓库是 **实验二（冻结 LeWM 潜在表示 → 预测 TwoRoom 智能体二维位置）修正版** 的可复现整理，包含：
源码、缓存输入、结果与逐帧预测、原始运行日志、Report/Pre 章节材料、独立抽查审计、复跑证据，以及课程提交所需的模板与检查清单。

---

## 1. 一句话总结

冻结官方 TwoRoom LeWM 权重，把缓存 CLS（192 维）送入**官方投影头**（`192 → 2048 → 192`，BatchNorm + GELU），
在**按原始 episode 隔离**且去除跨集合精确重复特征的测试集（3,427 帧 / 20 个 episode）上，用 OLS、Ridge 与 MLP 读出智能体位置：

- **OLS Linear**：Pearson r = **0.99716**，像素 RMSE = **4.45 px**（论文 Table 3 Linear：r = 0.996）
- **Ridge (λ=0.01)**：Pearson r = **0.99716**，RMSE = **4.45 px**
- **MLP**：Pearson r = **0.99959**，RMSE = **1.75 px**（论文 Table 3 MLP：r = 1.000，原文为舍入值）
- **Mean 基线**：RMSE = **59.75 px**（r 无定义）

> 结论：修正版的位置读出相关性仍与论文 Table 3 接近，冻结表示中保留了高精度的位置信息。
> 详细审计与复跑结果见 [`audit/实验二修正版_抽查结论.md`](audit/实验二修正版_抽查结论.md)。

![实验二修正版结果总览](figures/图5_修正版结果总览.png)

*图 5：实验二修正版结果总览——评测协议（左）、与论文 Table 3 的 Pearson r 对照（中）、位置 RMSE 对比（右）。由 `src/make_result_overview.py` 根据 `results/` 自动生成。*

## 2. 核心结果

| 来源 | 探针 | Pearson r | 标准化 MSE | RMSE / px |
|---|---|---|---|---|
| 论文 Table 3（TwoRoom agent position） | Linear | 0.996 | 0.008 ± 0.018 | — |
| 论文 Table 3 | MLP | 1.000 | 0.000 ± 0.000 | — |
| 原版（按轨迹切分，有 episode 重叠） | Ridge | 0.99679 | 0.004560 | 4.08 |
| 原版 | MLP | 0.99993 | 0.000113 | 0.63 |
| **修正版（正式结果）** | **OLS Linear** | **0.99716** | **0.005701** | **4.45** |
| **修正版（正式结果）** | **Ridge, λ=0.01** | **0.99716** | **0.005702** | **4.45** |
| **修正版（正式结果）** | **MLP（seed=42 单次）** | **0.99959** | **0.000901** | **1.75** |
| **修正版（基线）** | **Mean（开发集均值）** | — | **1.064228** | **59.75** |

- 测试集 3,427 帧；拟合/验证/测试 = **64 / 16 / 20** 个原始 episode，帧数 **11,833 / 3,968 / 3,427**。
- 原版按“运行轨迹”切分：同一原始 episode 可同时出现在 train/test（28 个 episode 重叠、2,391 条测试帧位于共享 episode、191 条测试 CLS 与训练集完全重复）。
- 修正版：按原始 `episode_idx` 重分（seed 42 抽 test，seed 43 抽 val），并用 float32 行字节 SHA-256 精确去重：
  - val 剔除 266 帧（4,234 → 3,968）；test 剔除 120 帧（3,547 → 3,427）；合计 19,614 → 19,228 帧（剔除 386 帧）。
  - fit / val / test 两两比较：episode 重叠 = 0，原始 CLS 精确哈希重叠 = 0，投影后特征精确哈希重叠 = 0。
- 论文 MSE 的标准化方式与 ± 定义未公开（Appendix F.2 只报告 MSE 与 Pearson r）；本组标准化 MSE 使用开发集（fit∪val）标签逐坐标标准差，仅作方向性对照。论文 MLP 的 `0.000` / `1.000` 为舍入值。

> 口径提醒：修正前后测试集与特征定义同时改变，因此像素误差从 4.08→4.45、0.63→1.75 的变化不能归因于某一项单独修改。
> 论文 Table 3 未公开探针训练协议（初始化、学习率、轮数等）；本仓库公开自设评估协议，详细说明见 Report 与 `audit/`。

## 3. 方法与关键修正

```text
TwoRoom 观测帧 (来自实验一规划评估轨迹)                    真实位置 (x, y)
        │                                                       │
        ▼                                                       │
冻结 ViT-Tiny（官方 encoder 权重，5,501,376 参数）               │
        │  CLS token (192 维)                                    │
        ▼                                                       │
官方投影头 projector：Linear(192→2048) → BatchNorm1d → GELU     │
                       → Linear(2048→192)  (792,768 参数，冻结)  │
        │  192 维潜在表示 z                                        │
        ├──────────────► OLS / Ridge（开发集）◄──────────────────┤
        └──────────────► MLP 192-256-256-2 ReLU ◄────────────────┘
                                │
                                ▼
              3,427 帧独立 episode 测试集：Pearson r / MSE / RMSE
```

**相对原版的关键修正**

1. **补齐官方投影头**：原版只使用投影前的 CLS（192 维）；修正版严格加载官方 `weights.pt` 中 `projector.*` 的 9 个参数键（与官方逐元素相同），对所有 19,614 条缓存 CLS 应用投影（`eval` 模式）。
2. **按原始 episode 隔离**：原版按 `traj_id` 切分（220 条轨迹）；同一原始 episode 会在不同评估轮次/策略下重复出现。修正版以 `episode_idx` 为切分单位（64/16/20）。
3. **精确重复特征剔除**：对原始 CLS 与投影特征分别做 SHA-256 行哈希；val 剔除与 fit 相同的行，test 剔除与整个开发集（fit∪val）相同的行；组内重复保留（本报告口径为“精确重复”，不包含近重复）。
4. **探针设置**：
   - OLS / Ridge 用 `dev = fit ∪ val`（15,801 帧）；特征/标签标准化统计来自 dev；Ridge 的 λ 由 dev 内按 episode 5 折交叉验证选择（候选 {0.01, 0.1, 1, 10, 100}，选中 0.01）。
   - MLP：`192-256-256-2` ReLU，Adam（lr=1e-3，weight_decay=1e-4），batch=256，训练 120 轮；按独立验证集（16 个 episode，3,968 帧）最低 MSE 保存参数（原包结果最优 epoch=100）；特征/标签标准化统计仅来自 fit。
5. **指标**：主口径 Pearson r 为 `x/y` 展平后计算（同时保存分坐标 r）；标准化 MSE = `mean(((pred-true)/dev_label_std)^2)`；像素 RMSE = `sqrt(mean((pred-true)^2))`（对 x,y 合并求均值）。

## 4. 仓库结构

```text
lewm-exp2-position-probe/
├── README.md                       # 本文件
├── LICENSE                         # MIT（本项目代码）；第三方资产归原作者
├── CITATION.cff                    # 引用信息（论文 + 本仓库）
├── requirements.txt                # 运行依赖（直接依赖）
├── requirements-tested.txt         # 本机审计复跑实际版本
├── requirements-ci.txt             # smoke_check 轻量依赖
├── environment.yml                 # conda 环境（可选）
├── src/
│   ├── run_corrected_probe.py      # 修正版主流程：投影→重划分/去重→OLS/Ridge/MLP→指标/预测/日志
│   ├── build_figures.py            # 由结果 JSON/CSV 重绘图 0–4 与对照 CSV
│   └── make_result_overview.py     # 生成图 5 结果总览（协议 / r / RMSE 一页图）
├── data/
│   ├── README.md
│   └── 原版实验二_输入.zip           # 19,614×192 CLS 缓存 + positions + traj/episode ids + meta（14 MB）
├── results/                        # 修正版正式结果（原包实测）
│   ├── corrected_metrics.json      # 全部指标 + 协议 + 环境信息
│   ├── prior_metrics.json          # 原版（按轨迹划分）指标存档
│   ├── split_audit.json            # 划分/去重审计（episode ids、数量、重叠）
│   ├── split_record.csv            # 19,614 行逐帧 split 标签（fit/val/test/excluded）
│   ├── test_predictions.csv        # 3,427 行测试集逐帧预测（Mean/Linear/Ridge/MLP）
│   ├── mlp_train_log.json          # 120 轮 train/val 曲线数据
│   ├── mlp_weights.pt              # MLP 最优参数（epoch 100）
│   ├── mlp_scalers.npz             # MLP 标准化统计
│   ├── linear_models.npz           # OLS/Ridge 权重 + 特征/标签统计
│   ├── projected_features.npz      # 19,614×192 投影后特征（可由 projector 逐位重放）
│   ├── projector_weights.pt        # 官方 projector.* 9 个键（3.2 MB）
│   ├── cache_validation.json       # 9 帧缓存 CLS 抽样核验（min cosine 0.99999982）
│   ├── verification.json           # 哈希/划分/重算/重放验证汇总
│   ├── run.log                     # 原包完整运行日志
│   └── 论文与修正前后指标.csv         # 论文/原版/修正版指标对照
├── figures/                        # 图 0–4 的 PNG + PDF（与 Report/Pre 对应）+ 图5_修正版结果总览
├── docs/
│   ├── 01_Pre汇报材料_修正版.docx / .pdf
│   ├── 02_Report实验二复现与差异分析_修正版.docx / .pdf
│   ├── 原始交付包_README_阅读与使用说明.txt
│   ├── 提交材料检查清单.md           # 课程提交材料 1–8 项逐项对照
│   └── templates/                  # 附录 A 分工表 / B 个人贡献声明 / C 复现日志 模板
├── audit/                          # 独立抽查与本地复跑证据（详见 audit/README.md）
│   ├── 实验二修正版_抽查结论.md
│   ├── 复跑对照表.csv
│   ├── *.json                      # audit_findings / torch_verify / official_checkpoint_verify / ...
│   └── repeat_results/             # 本机重训摘要与日志
├── tools/
│   └── smoke_check.py              # 无 torch 的轻量自检（哈希 + 指标复算 + 划分一致性）
└── .github/workflows/ci.yml        # push/PR 自动运行 smoke_check
```

## 5. 快速开始

### 5.1 环境

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

- **原包实际运行环境**（见 `results/run.log`）：Python 3.12.14，`torch==2.5.1+cpu`，`numpy==2.5.5`，`matplotlib==3.11.2`，CPU 4 线程，约 68.5 s。
- **本次审计本机复跑环境**（见 `audit/repeat_results/run_stdout.txt`）：Python 3.10.9，`numpy==1.26.4`，`torch==2.3.0+cu118`，CPU 4 线程，约 67.8 s。
- `requirements-tested.txt` 给出本机实际直接依赖版本；`requirements.txt` 给出较宽松的可安装范围。若必须逐位对齐原包 MLP 数字，请使用原包环境并在报告里注明。

### 5.2 用缓存 CLS 复跑主实验（约 70 s，CPU 即可）

```bash
python src/run_corrected_probe.py \
  --original data/原版实验二_输入.zip \
  --projector results/projector_weights.pt \
  --output rerun \
  --threads 4
```

输出写入 `rerun/`（`corrected_metrics.json`、`test_predictions.csv`、`mlp_train_log.json` 等）。
预期：`Mean / Linear / Ridge` 与 `results/corrected_metrics.json` 一致到 1e-12 量级；MLP 因 seed/torch 版本可能有小幅差异（见 §6）。

### 5.3 用官方完整权重核验（可选）

```bash
# 从 Hugging Face 下载（72,290,849 B；SHA-256 566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd）
# https://huggingface.co/quentinll/lewm-tworooms/resolve/main/weights.pt
python src/run_corrected_probe.py \
  --original data/原版实验二_输入.zip \
  --checkpoint weights.pt \
  --output rerun_official \
  --threads 4
```

脚本会先校验 `weights.pt` 的 SHA-256，再抽取 `projector.*` 权重（9 个键）。
如需复做 9 帧缓存 CLS 抽样核验（需 `transformers`，并准备实验一的三份证据 ZIP 目录）：

```bash
python src/run_corrected_probe.py --original data/原版实验二_输入.zip \
  --checkpoint weights.pt --evidence-dir /path/to/evidence_dir \
  --output rerun_official --threads 4
```

### 5.4 重绘图表 / 轻量自检

```bash
python src/build_figures.py --results results --figures figures_regenerated
pip install -r requirements-ci.txt
python tools/smoke_check.py
```

`tools/smoke_check.py` 不需要 torch：校验输入/投影权重哈希，复算 `test_predictions.csv` 的全部指标并与 `results/corrected_metrics.json` 对比，检查 `projected_features.npz` 与 `split_record.csv` 行数/对齐。CI（`.github/workflows/ci.yml`）在每次 push/PR 自动运行它。

## 6. 审计摘要与已知提醒

2026-12-23 独立审计（完整报告：[`audit/实验二修正版_抽查结论.md`](audit/实验二修正版_抽查结论.md)；产物见 [`audit/README.md`](audit/README.md)）：

**通过项（摘要）**
- 输入包 SHA-256 `0924c394…feeb46c`、`projector_weights.pt` SHA-256 `72947a1f…99a894`、官方 `weights.pt` SHA-256 `566f2236…0f7dd` 全部核对一致。
- 官方 `jepa.py` 的 `encode` 路径（`encoder → CLS → projector`）与 `module.py` 的 `MLP` 结构、`config/train/model/lewm.yaml` 配置一致；包内 `projector_weights.pt` 与官方 `projector.*` **逐元素完全相同**。
- 独立重算切分/去重/帧数账本（64/16/20、11,833/3,968/3,427、剔除 266+120=386）与 `split_audit.json`、`split_record.csv` 完全一致；跨集合 episode/精确哈希重叠均为 0。
- 从 `test_predictions.csv` 独立复算所有指标与 `corrected_metrics.json` 最大绝对差 ≤ 5.6e-16；用保存的 `linear_models.npz` / `mlp_weights.pt` 重放预测与 CSV 完全一致；`projected_features.npz` 可由 `projector_weights.pt` 逐位重放（max diff 0.0）。
- 原版泄漏复核：train 15,718 / test 3,896；test 35 个 episode；重叠 28 个 episode；2,391 条共享 episode 测试帧；191 条精确重复 CLS——全部与包内审计一致。
- MLP 日志：120 轮，最优验证 MSE 0.009527142159640789 出现在 **epoch 100**，与 `corrected_metrics.json` 一致。
- 缓存 CLS：包内 9 帧抽样 min cosine = 0.99999982，max abs diff = 9.82e-05，标签严格对齐；审计用官方权重 + HF ViT 独立复验其中“第一轮”来源 3 帧（episode 644，帧 0/7/14）结果一致（min cosine 0.99999982，max abs diff 7.25e-05）。

**重要提醒**

1. **MLP 单次数字对 seed / torch 版本敏感**。包内是 seed=42、torch 2.5.1+cpu 的单次实测；本机 torch 2.3.0 复跑得 r=0.9994948、RMSE=1.8801 px（最优 epoch 101）。本机 5 个 seed（0/1/42/43/44）范围：**r 0.99936–0.99960，RMSE 1.70–2.13 px，标准化 MSE 0.000875–0.001389，最优 epoch 56–105**。包内 0.99959 / 1.75 px 落在正常波动范围内（偏上沿）。对外建议写“MLP r≈0.9996（seed=42 单次）；5 seed 范围约 0.99936–0.99960 / 1.70–2.13 px”，不要把 0.99959 当成跨环境常数。Linear/Ridge 为确定性解，无此问题。
2. **原版输入包 `predictions.csv` 实为 MLP 预测**（与 `mlp_predictions.csv` 字节完全相同，r=0.999925、RMSE=0.630 px），并非原版 README 所写的 Ridge 逐帧预测。原版 Ridge 指标本身可复现：重新运行原版 `exp2_stage2_probe.py` 得 λ=0.1、r=0.9967893377、RMSE=4.0763 px、标准化 MSE=0.00455992，与 `prior_metrics.json` / `metrics.json` 一致。**这只影响原版旧存档证据，不影响修正版结果**；如附录要引用原版逐帧预测，请重跑原版 Ridge 替换。
3. **CLS 缓存来源措辞**：缓存是组员按 HF ViT-Tiny 结构纯 PyTorch 复现并严格加载官方 `encoder.*` 权重后提取的（不是官方 HF `ViTModel` 直接提取）；抽样 9 帧余弦 ≥ 0.99999982。报告中“复用经抽样核验的组员 CLS 缓存，官方投影头及所有探针本轮实际执行”的写法准确；不要写成“全部用官方 HF ViT 重新提取”。
4. **去重口径**：“跨集合重复特征 = 0”指 float32 行字节级完全相同的精确重复（原始 CLS 与投影特征都检查），不是近重复/语义相似度去重；报告已写明“无法排除来自同一环境的相似画面”，对外请保留“精确重复”限定。
5. 官方仓库（commit `8edfeb3`）**没有独立探针脚本**；论文 §5.1 / Appendix F.2 只报告 MSE 与 Pearson r，未给出初始化、学习率、轮数等探针训练细节。组内协议为公开自设，与论文不是严格同协议。
6. 采样来自实验一规划评估轨迹（100 个原始 episode / 19,614 帧），不是论文完整离线数据集；结论限于官方 TwoRoom LeWM 权重与当前探针设置。

## 7. 数据、权重与引用

- 论文：Maes, L., Le Lidec, Q., Scieur, D., LeCun, Y., & Balestriero, R. (2026). *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*. arXiv:2603.19312v2. <https://arxiv.org/html/2603.19312v2>
- 官方代码：<https://github.com/lucas-maes/le-wm>（commit `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`，`fix data config`，2026-05-22）
- 官方权重/配置：<https://huggingface.co/quentinll/lewm-tworooms>（`weights.pt`，SHA-256 `566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd`；`config.json`）
- 论文 Table 3 / Appendix F.2 原文：TwoRoom agent position probing（Linear MSE 0.008±0.018, r 0.996；MLP MSE 0.000±0.000, r 1.000）。

```bibtex
@article{maes2026lewm,
  title   = {LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author  = {Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal = {arXiv preprint arXiv:2603.19312v2},
  year    = {2026}
}
```

## 8. 课程提交与团队信息（请全组补全）

- 本仓库为**全组最终提交中的“实验二（TwoRoom 位置探针，修正版）”部分**。全组最终提交仍需合并：实验一、论文精读、最终合并版 Report PDF、最终 PPT、分工表、四份个人贡献声明、各人复现日志。
- 请阅读 [`docs/提交材料检查清单.md`](docs/提交材料检查清单.md)，按作业要求填写 [`docs/templates/`](docs/templates/) 中的附录 A/B/C 模板并本人签名。
- **Git 身份提示**：本地初始提交使用了通用作者 `LeWM Group <lewm-group@users.noreply.github.com>`，仅用于整理；正式提交前请按实际贡献让各成员用自己的 GitHub 账号提交，或重置/重写提交作者，使 commit 能对应到具体成员（作业 6.4 要求）。推送前请先替换 `README.md` 中的 `OWNER` 并设置你的 remote。
- **AI 辅助披露（草稿，请按实际情况修改）**：
  > 本组在论文理解、复现排错、代码审计、材料整理与报告写作中使用 AI 工具辅助梳理逻辑、检查数值一致性与排版表达；所有数据、结论与个人贡献均经本人核对确认，最终内容由本人负责。

## 9. 许可与致谢

- 本项目自写代码与文档采用 MIT License（见 [`LICENSE`](LICENSE)）。
- LeWorldModel 官方代码、权重、论文与图表等第三方资产版权归原作者所有；本仓库仅用于课程学习与复现，引用请遵循原始许可与引用规范。
