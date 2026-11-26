# SIT-PET 原始数据与天气

训练用的半年数据在 [SIT-PET v1.1 派生数据](../processed/sitpet_v1_1/README.md)。本目录保留重建所需的天气和路口文件，以及官方数据说明。

| 目录 | 内容 |
| --- | --- |
| `sitpet/signals/` | 官方信号状态、信号位置和场景对应关系。状态文件用 Git LFS 存储。 |
| `sitpet/layout/` | 路口示意图、进出口和斑马线区域、轨迹筛选区域。 |
| `sitpet/metadata/` | 官方字段说明、许可、发布记录和场景定义。 |
| `weather/freisaal_145/` | Freisaal 145 站的[小时观测 CSV](weather/freisaal_145/freisaal_hourly_202501_06.csv)和[请求参数](weather/freisaal_145/freisaal_request.json)。观测覆盖 2025 年 1–6 月，另含前一天缓冲。 |

[manifest.json](manifest.json) 记录本目录源文件的来源、大小和 SHA-256 校验值。天气的原始接口响应、元数据和早期一周匹配表可从[历史版本](https://github.com/ChristinaChenmohan/traffic-prediction-signal-control/tree/7f97637ce2b3ed09c2dec30bde088d94a131a2ee/data/raw/weather)取回。半年重建直接用这里的小时观测 CSV，逐个预测起点向过去匹配天气。

## 下载原始轨迹与信号

在仓库根目录运行以下命令，从 [SIT-PET v1.1](https://zenodo.org/records/19231310) 下载 181 天轨迹和官方信号压缩包。原始轨迹放在本地 `group_a/research/sitpet_full_public/raw/`，下载支持断点续传。[原始轨迹索引](../processed/sitpet_v1_1/raw_tracks_index.json)

```bash
python group_a/research/sitpet_three_months/download.py --full
python group_a/research/sitpet_week_validation/signals/download_signals.py
```

完整的处理步骤见[半年数据复现说明](../processed/sitpet_v1_1/README.md#校验与复现)。轨迹、信号和[小时气象站数据](https://data.hub.geosphere.at/en/dataset/klima-v2-1h)均采用 CC BY 4.0 许可。
