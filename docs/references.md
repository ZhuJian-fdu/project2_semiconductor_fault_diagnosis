# 文献与资料范围

|研究与年份|链接与 DOI|本项目借鉴范围|
|---|---|---|
|Furnari 等，An Ensembled Anomaly Detector for Wafer Fault Detection，2021|[10.3390/s21165465](https://doi.org/10.3390/s21165465) · [开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC8398345/)|通过 Europe PMC 的全文 XML 查阅数据预处理、分步骤建模、投票与结果段。采用多窗口聚合，未复刻论文集成投票。|
|Jackson 与 Mudholkar，Control Procedures for Residuals Associated With Principal Component Analysis，1979|[10.1080/00401706.1979.10489779](https://doi.org/10.1080/00401706.1979.10489779)|残差空间控制，采用验证分位数替代参数控制限。|
|Liu 等，Isolation Forest，2008|[10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17)|随机划分与短路径异常，用于窗口统计特征。|
|Liu 等，Isolation-Based Anomaly Detection，2012|[10.1145/2133360.2133363](https://doi.org/10.1145/2133360.2133363)|子采样和隔离评分的扩展讨论，解释树模型基线。|
|Sakurada 与 Yairi，Anomaly Detection Using Autoencoders with Nonlinear Dimensionality Reduction，2014|[10.1145/2689746.2689747](https://doi.org/10.1145/2689746.2689747)|低维表征与非线性重构，作为正常建模和变量归因依据。|
|Bai 等，An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling，2018|[10.48550/arXiv.1803.01271](https://arxiv.org/abs/1803.01271) · [作者代码](https://github.com/locuslab/TCN)|因果卷积、空洞率和残差消融，项目采用显式左填充。|
|Concurrent Estimation of Remaining Useful Life for Multiple Faults in an Ion Etch Mill: A Data-driven Approach，2018|[10.36001/phmconf.2018.v10i1.591](https://doi.org/10.36001/phmconf.2018.v10i1.591)|多类故障寿命估计背景，预警转换单独依据竞赛定义。|

除首篇外仅参考公开书目、可见摘要或任务给出的原理，未逐篇核对全文。CNN 使用 [Conv1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html) 的一维互相关定义。三个数据入口与许可范围见 [数据说明](../data/README.md)。
