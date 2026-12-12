1. 初始化 Git 和 Python 3.11 环境。系统 Python 3.9 未装 torch，RTX 5090，驱动支持 CUDA 12.9，磁盘可用 34T。
2. 已核对论文和仓库、校验 ZIP、完成两组 EDA 和拆分。D1/D2 窗口 35669/3409。官方无训练正例，单列 D2 grouped。
3. PCA 和 IF 已按正常训练、验证 95% 分位、测试一次的协议运行，见 outputs/reports。
4. 完成 AE、CNN 袋均值分类和断点恢复。基础测试 8 项通过。
5. TCN 分类、因果编码重构已运行，感受野 29。9 项测试通过。
6. 已生成离线诊断报告和图，包含误报、漏报类别及积分梯度扰动证据。
7. 已实现 PHM 停机预警与 TEP 端点分类、事件评价。官方文件正在分块下载并校验，待实测。
8. D1/D2 和 D2 grouped 三种子基线、D2 两套消融、PCA 人工扰动与 CPU smoke 均已完成。TEP 和 PHM 官方文件成功取得。

9. 验收完成。Linux Python 3.11，独立 .venv 复用本机已有的兼容 Python 包副本，再于虚拟环境补齐 pyreadr 等依赖，pip check 通过。PyTorch 2.7.1+cu128 使用空闲 GPU，CPU smoke 完成。修复人工扰动覆盖原 T² 数组的问题。九个主命令帮助入口、模型重载、17 项 pytest、Ruff、78 项非 smoke 结果对应权重与验证阈值、284 对图片均已检查。D2 先分阶段训练，后用 run_all --reuse 重建完整结果。详见 outputs/acceptance.log 和 outputs/verify.log。

没有进行中的任务。未在 Windows 实机、全量 PHM/TEP 或产线执行。原因包括本次 Linux 环境、窗口展开资源、缺少独立生产标注。D1 未做全消融，重点放在正例充足的 D2。后续优先扩大独立设备和故障周期覆盖，并取得步骤、时间及变量的真实标注。仓库仅收录代码、配置、说明与精选研究结果。
