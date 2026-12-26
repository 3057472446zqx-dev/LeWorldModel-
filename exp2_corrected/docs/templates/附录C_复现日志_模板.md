# 附录 C · 复现日志（模板，每人每次/每周一行）

> 作业要求：日期/时间戳、成员、工作内容、用时、遇到的问题、解决方法、产出（文件/commit 链接）。
> 建议每完成一次工作就补一行；commit 链接在推送 GitHub 后补全。

| 日期/时间 | 成员 | 工作内容 | 用时 | 遇到的问题 | 解决方法 | 产出（文件 / commit 链接） |
|---|---|---|---|---|---:|---|
| 2026-12-__ | 【待填】 | 【待填】 | __ h | 【待填】 | 【待填】 | 【文件 / commit hash】 |
| | | | | | | |
| | | | | | | |

## 实验二关键日志（可直接引用）
- 原始修正版运行：`results/run.log`（Python 3.12.14，torch 2.5.1+cpu，CPU 4 线程，约 68.5 s）
- 独立抽查与本地复跑：`audit/实验二修正版_抽查结论.md`、`audit/repeat_results/run_stdout.txt`（本机 torch 2.3.0，约 67.8 s）
- 关键产出：`results/corrected_metrics.json`、`results/test_predictions.csv`、`results/split_audit.json`
