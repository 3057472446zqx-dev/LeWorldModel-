# TwoRoom 位置探针复现（官方离线数据抽样版）

本次实验使用官方 TwoRoom 数据和预训练权重，冻结编码器及投影头，比较均值基线、普通线性回归、岭回归和 MLP。主实验以原始 episode 为单位，抽取 1,000 条轨迹，每条 8 帧，测试 1,200 帧。补充实验随机抽取 4,000 帧，测试 800 帧。两套划分各自独立评估。以 probe_metrics.json 为本轮结果记录。

## 运行说明

使用 Python 3.12，执行 `python -m pip install -r requirements.txt`。本轮主实验使用 CPU 版 PyTorch 2.5.1 和 Transformers 4.51.3。

有现成的 LeWM_Probe_OfficialSample.zip 时，将样本压缩包放在本目录，直接运行以下两行。

```bash
python run_tworoom_probe.py --sample LeWM_Probe_OfficialSample.zip --output results --batch-size 32 --threads 8
python build_probe_figures.py --sample LeWM_Probe_OfficialSample.zip --results results --figures figures
```

如需从头抽样，将官方数据中的 tworoom.h5 放至本目录上一级的 stablewm/，将官方模型 config.json 和 weights.pt 放至上一级的 downloads/hf_tworoom/。在本目录执行 `python export_probe_sample.py` 生成样本包，再执行上述命令。样本和权重另行获取，数据来源与校验值见 data_provenance.json。绘图需要支持中文的字体。

## 来源

- [论文 Table 3](https://arxiv.org/html/2603.19312v2)
- [官方仓库](https://github.com/lucas-maes/le-wm)
- [官方数据](https://huggingface.co/datasets/quentinll/lewm-tworooms)
- [官方权重](https://huggingface.co/quentinll/lewm-tworooms)

---

## 实验二修正版（组员数据修正版 + 独立审计）

本目录根下的 `run_tworoom_probe.py`、`probe_metrics.json` 等为**官方离线数据抽样版**实验二；`exp2_corrected/` 为另一份**基于实验一规划轨迹缓存的组员数据修正版**（19,614 帧 / 100 个原始 episode），两者采样来源与测试集不同，请分开引用、不要混用数字。

- 主结果：OLS Linear r=0.99716 / RMSE 4.45 px；Ridge λ=0.01 r=0.99716 / 4.45 px；MLP r=0.99959 / 1.75 px（seed=42 单次）；Mean 基线 RMSE 59.75 px。
- 修正：补齐官方投影头（192→2048→192）、按原始 episode 重划 64/16/20（11,833 / 3,968 / 3,427 帧）、剔除跨集合精确重复特征。
- 完整说明、复现步骤与审计报告：`exp2_corrected/README.md`、`exp2_corrected/audit/实验二修正版_抽查结论.md`。
- 结果总览图：`exp2_corrected/figures/图5_修正版结果总览.png`。
