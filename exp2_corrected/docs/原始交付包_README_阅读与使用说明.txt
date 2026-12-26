实验二修正版（组员原始数据）

一、正式结果
论文 Linear r=0.996、MLP r=1.000。修正版 OLS Linear r=0.99716，Ridge r=0.99716，MLP r=0.99959。
测试帧 3,427 张，原始 episode 无跨集合重叠，精确重复特征跨集合重叠为0。
原版使用 CLS；修正版应用官方投影头并修正划分。两次实验采样范围及特征定义不同，MSE 的论文口径未公开。

二、呈现材料
01_Pre汇报材料_修正版.docx：三页 PPT 的内容、时间、讲稿与答辩。
02_Report实验二复现与差异分析_修正版.docx：正文、方法、结果与局限，可并入总报告。
03_图表素材：5张 PNG（PPT 可插入）及对应 PDF。
04_实验数据与日志：原始输入ZIP、修正版源码、运行日志、权重、逐帧预测、验证记录、训练曲线、对照CSV。

三、重复运行
进入 04_实验数据与日志。需要 Python 3.12、numpy、PyTorch CPU。脚本运行示例（投影头权重已从完整官方权重提取）：
python run_corrected_probe.py --original 原版实验二_输入.zip --projector projector_weights.pt --output repeat_results --threads 4
如需从完整官方权重核验 SHA-256，请从 https://huggingface.co/quentinll/lewm-tworooms 获取 weights.pt，然后以 --checkpoint weights.pt 代替 --projector projector_weights.pt。若同时提供实验一证据ZIP目录 --evidence-dir，可重复9帧抽样核验（需 transformers）。
python build_figures.py --results repeat_results --figures repeat_figures

原始 CLS 特征来自组员原版提交包。官方模型的投影头和探针均在本轮本地实际运行。完整源码与日志可供老师核查。
