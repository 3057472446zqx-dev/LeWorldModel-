# repeat_results/（本机复跑摘要）

本目录保存本地抽查时用 `src/run_corrected_probe.py` 重新训练的输出（未重复保存大体积的 projected_features.npz / 模型权重，以控制仓库体积）。

- 运行环境：Python 3.10.9，numpy 1.26.4，torch 2.3.0+cu118（CPU，4 线程）
- 命令：`python src/run_corrected_probe.py --original data/原版实验二_输入.zip --projector results/projector_weights.pt --output audit/repeat_results --threads 4`
- 结果：Mean / Linear / Ridge 与包内一致；MLP 因 torch 版本与随机性不同，r=0.9994948、RMSE=1.8801 px、best_epoch=101（包内为 0.9995873 / 1.7458 px / epoch 100）。
- 完整日志：`run_stdout.txt`
