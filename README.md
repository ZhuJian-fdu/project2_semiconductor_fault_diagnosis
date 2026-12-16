# 基于多变量时序数据的半导体工艺异常检测与故障溯源

Semiconductor Process Anomaly Detection and Fault Diagnosis

用多传感器轨迹识别异常对象，定位候选时间区间、工艺步骤及相关变量。以 ST-AWFD 为核心，PHM 2018 用于停机预警，TEP 用于有注入真值的故障分类和延迟评价。项目仅涉及软件研究。

[零基础导读](docs/beginner_guide.md) · [PHM 多步骤溯源](docs/phm_trace/README.md) · [实验分析](docs/results_analysis.md) · [78 条正式实验记录](docs/results/metrics.csv) · [均值与标准差](docs/results/summary.csv) · [诊断示例](docs/results/case_1_1.png)

D2 官方基线中 PCA 的 Macro-F1 为 0.926，召回 1.000，误报率 0.173。单种子分步骤 PCA 达到 0.960，漏掉 10 个阳性。D1 仅两个阳性。PHM 跨设备预警表现很弱。TEP 为化工仿真，不能代表半导体设备。

```mermaid
flowchart LR
 A[原始数据审计] --> B[按独立对象划分]
 B --> C[正常训练参考系]
 C --> D[步骤窗口与掩码]
 D --> E[正常建模 PCA / IF / AE / TCN-AE]
 D --> F[弱监督或末端分类 CNN / TCN]
 E --> G[验证集定阈]
 F --> G
 G --> H[测试评价和失败分析]
 H --> I[候选时间、步骤和变量报告]
```

## 获取项目

```bash
git clone https://github.com/ZhuJian-fdu/project2_semiconductor_fault_diagnosis.git
cd project2_semiconductor_fault_diagnosis
```

仓库保留源码、配置、研究文档、指标汇总与代表性图表。原始数据、训练权重和完整运行日志留在本地。首次克隆后请按下方步骤下载数据并训练，再执行评价与诊断。

## 环境

从项目根目录执行。已有本地 .venv 时直接激活，新机器推荐 Python 3.11。

Linux Bash

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

下面两条 PyTorch 命令任选其一。本次 Linux 环境使用 2.7.1+cu128。

```bash
# CPU
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
# NVIDIA CUDA 12.8
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
```

```bash
python -m pip install -r requirements.txt
python -m pip check
python scripts/check_environment.py
```

设备默认 auto，可加 --device cpu、--device cuda 或 --device cuda:0。传统模型使用 CPU。多卡机器可设置 CUDA_VISIBLE_DEVICES。低显存可减少 YAML 的 batch_size。数据张量仍需装入内存，扩展集优先使用随附子集。

## 一键流程与验收

[下载、手动放置与许可](data/README.md)。ST 数据来自 STMicroelectronics，按 CC BY-NC-SA 4.0 用于非商业研究，引用 Furnari 等（2021）。原始数据与权重只保留在本地。重跑会更新同名输出。

```bash
python scripts/download_data.py --dataset st_awfd
python -m pytest tests/ -v
python scripts/run_all.py --config configs/smoke.yaml
python scripts/run_all.py --config configs/st_awfd.yaml --part D2
python scripts/analyze_data.py --dataset st_awfd --part D1
python scripts/run_benchmark.py --dataset st_awfd --part D1
python scripts/run_all.py --dataset st_awfd --part D2 --protocol grouped
python scripts/verify_results.py
```

smoke 在 D2 grouped 的每个集合抽 64 个真实对象，CPU 两轮，隔离在 D2_grouped_smoke。run_all 执行 EDA、预处理、基线、报告及消融。run_benchmark 生成基线和汇总。已有权重可在批量命令追加 --reuse，核对主要配置后重新打分。verify_results 核验已有实验并刷新 docs/results，汇总排除 smoke。

## 分阶段执行

```bash
python scripts/analyze_data.py --dataset st_awfd --part D2
python scripts/prepare_data.py --config configs/st_awfd.yaml
python scripts/train.py --dataset st_awfd --model pca
python scripts/train.py --dataset st_awfd --model isolation_forest
python scripts/train.py --dataset st_awfd --model autoencoder
python scripts/train.py --dataset st_awfd --model tcn_ae
python scripts/train.py --dataset st_awfd --protocol grouped --model cnn1d
python scripts/train.py --dataset st_awfd --protocol grouped --model tcn
python scripts/evaluate.py --dataset st_awfd --protocol grouped --model tcn
python scripts/diagnose.py --dataset st_awfd --part D1 --model pca
python scripts/run_benchmark.py --dataset st_awfd --part D2
python scripts/run_ablation.py --dataset st_awfd --part D2
```

ST 发布版只有 MaterialID 级标签。官方训练集没有正例，默认仅运行 Track A。单模型 tcn 在 ST official 自动使用 tcn_ae。分类 CNN、TCN 请显式选择 D2 grouped。它重新划分全部 D2，不能与官方测试直接比较。批量实验可用 --track A 或 --track B（需有训练正例），--seed 42 可改为单次运行。恢复训练在原命令后加 --resume。evaluate 与 diagnose 从原始数据重建特征并加载最佳权重，保持数据、配置、协议和种子一致。自定义配置请先归档同名输出。

## 扩展实验

```bash
python scripts/download_data.py --dataset phm2018
python scripts/run_phm.py
python scripts/download_data.py --dataset tep
python scripts/analyze_data.py --dataset tep
python scripts/run_benchmark.py --dataset tep
python scripts/evaluate.py --dataset tep --model tcn
python scripts/diagnose.py --dataset tep --model tcn
python scripts/verify_results.py
```

run_phm 读取 configs/phm2018.yaml，运行三档 PCA 和中间档 CNN。PHM 按设备划分公开训练文件，每 20 个千行块取一个。TEP 配置 runs=10，每类取前 10 个仿真编号。均以窗口末端为监督单位。完整 TEP 不宜在小内存机器直接展开全部窗口。

## 诊断示例

下图展示 D2 的一个真阳性对象。上排对照传感器曲线与窗口分数，中排给出步骤排序和变量贡献，下排展示贡献随时间的变化。归一化时间轴上的超限区间只能作为复查线索。

![D2 官方划分 PCA 诊断案例](docs/results/case_1_1.png)

## 目录与证据

|位置|内容|
|---|---|
|configs、scripts、tests|配置、命令行和测试|
|src/datasets、models、training|读取、分组、预处理、模型和训练|
|src/evaluation、diagnosis、visualization|指标与对照实验、归因、图表|
|notebooks/data_exploration.ipynb|ST 探索，可选 Jupyter 内核运行|
|data/processed/协议/变体|split.csv、windows.csv、indices.npz、scalers.joblib 和清洗记录|
|outputs/checkpoints、logs|最佳权重、恢复断点、逐轮损失和指标|
|outputs/reports、figures|按协议/变体/模型/种子组织的评价、预测、诊断和 PNG/PDF|
|docs|[概览](docs/project_overview.md)、[数据](docs/data_description.md)、[模型](docs/model_theory.md)、[实验设计](docs/experiment_design.md)、[文献](docs/references.md)、[进度](docs/progress.md)|

例如 outputs/reports/D2/base/pca/42/case_1_1.json 是一例真阳性。配套 CSV 给出分数和步骤排名。ST 时间、步骤与通道缺少真实定位标签，PHM 预警窗口没有异常起始真值。任何传感器解释都需要工程复核。

## PHM 多步骤停机回顾

[实验设计、实测结果与复跑命令](docs/phm_trace/README.md)涵盖 20 台设备的 1211 个停机事件。680 个事件前存在至少五步的连续加工轨迹。候选步骤和变量排名仍需独立验证。该实验单独保存，不计入原 78 条基准。
