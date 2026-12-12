# 数据取得与核查

在项目根目录激活虚拟环境后运行。下载器不覆盖已存在的正式原件。校验失败时先将损坏文件移出 raw，确认来源版本后再重试。

|来源与权限|手工放置|自动下载、读取与验证|
|---|---|---|
|[STMicroelectronics/ST-AWFD](https://github.com/STMicroelectronics/ST-AWFD) 的 Datasets 目录，[CC BY-NC-SA 4.0](https://github.com/STMicroelectronics/ST-AWFD/blob/main/LICENSE)。仅非商业研究，署名 STMicroelectronics 和 Furnari 等，分享改编数据须遵守相同许可。|原封保留 D1.zip、D2.zip 至 data/raw/st_awfd/|运行下方第一条命令，逐个比对内置 SHA-256。|
|[PHM Society 2018](https://phmsociety.org/conference/annual-conference-of-the-phm-society/annual-conference-of-the-prognostics-and-health-management-society-2018-b/phm-data-challenge-6/) 的 [官方 Drive 链接](https://drive.google.com/open?id=15Jx9Scq9FqpIGn8jbAQB_lcHSXvIoPzb)。公开挑战，未找到独立的开放再分发许可。仅用于本地研究，商用或再分发需向提供方确认。[NASA 入口](https://c3.ndc.nasa.gov/dashlink/resources/1009/) 本次 TLS 连接失败。|将 phm_data_challenge_2018.tar.gz 放入 data/raw/phm2018/ 或自行解出 train/*.csv 和 train/train_faults/*.csv，令 train 位于该目录下。无需提交竞赛预测。|第二条命令支持分段续传，核对包大小、表头、设备与故障匹配。预留至少 55 GB。|
|[Harvard Dataverse, Rieth 等](https://doi.org/10.7910/DVN/6C3JR1) 的 Terms of Use 为公有领域贡献，保留第三方权利，无担保，不暗示作者背书。|下载 TEP_FaultFree_Training、TEP_FaultFree_Testing、TEP_Faulty_Training、TEP_Faulty_Testing 四个原始 .RData 至 data/raw/tep/。|第三条命令按官方 MD5 校验后用 pyreadr 逐文件读取。首次转换仍需读完整 RData，建议至少 16 GB 可用内存。|

```bash
python scripts/download_data.py --dataset st_awfd
python scripts/download_data.py --dataset phm2018
python scripts/download_data.py --dataset tep
python scripts/analyze_data.py --dataset st_awfd --part D1
python scripts/analyze_data.py --dataset st_awfd --part D2
python scripts/analyze_data.py --dataset phm2018
python scripts/analyze_data.py --dataset tep
```

手动放置后可直接用 analyze_data 验证。原始数据、缓存、模型不进入 Git。只加载自己生成的 pickle、joblib 和断点。更换原件或算法时请使用新的输出目录或先归档旧缓存。
