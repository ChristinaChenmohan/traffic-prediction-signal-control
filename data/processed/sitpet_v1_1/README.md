# SIT-PET v1.1 半年派生数据

数据范围为 2025-01-01 00:00 至 2025-07-01 00:00（UTC，右端不含），共 181 天。表采用 UTF-8 CSV 和 gzip 压缩，Pandas 可以直接读取。

| 文件 | 行数 | 内容 |
|---|---:|---|
| [traffic_weather_15min.csv.gz](traffic_weather_15min.csv.gz) | 17,376 | 四进口车流、天气、日历与车流覆盖标记 |
| [signal_states_15min.csv.gz](signal_states_15min.csv.gz) | 17,376 | 六个机动车灯组的红、黄、绿、红黄、未知和缺失秒数 |
| [pedestrian_crosswalks_15min.csv.gz](pedestrian_crosswalks_15min.csv.gz) | 17,376 | 四条斑马线的行人轨迹计数与覆盖标记 |
| [training_windows_with_history_signals.csv.gz](training_windows_with_history_signals.csv.gz) | 10,722 | 车流和天气合格的窗口，含过去四段灯态与完整性标记 |
| [training_windows_with_pedestrians.csv.gz](training_windows_with_pedestrians.csv.gz) | 9,623 | 车流、天气、灯态和行人均通过覆盖检查的窗口 |

`training_windows_with_pedestrians.csv.gz` 中的9,623个窗口为离线来源/对照版本，历史计数采用完整轨迹分类。两轮车辆时间试验后，主方案改为A3前缀确认与按起点查询可用历史；共用10,722行/27特征训练包位于`data/training/sitpet_asof_v1/`，复用和验收见[新版预处理说明](../../../group_a/docs/data_preparation.md)。当前9,546行缓冲版也属于独立离线对照。[冻结时间口径](../../../experiment/docs/final_data_timing_solution.md)

本目录的完整轨迹行人表用于离线分析和 SUMO 仿真需求。车流预测实验使用[训练包内按预测时刻对齐的行人和天气特征](../../training/sitpet_asof_v1/README.md#行人和天气扩展特征)。

## 字段和统计口径

- 每个训练窗口以 `origin_timestamp_utc` 标识预测起点。`past_60m_`、`past_45m_`、`past_30m_`、`past_15m_` 对应之前四个 15 分钟段。四个 `*_target_first_touch` 列是下一段的四进口观测机动车数量。
- 灯组包括东、西右转和南、北左转与直行。灯态表按时间段计累计秒数，每组每行各状态合计 900 秒。作者披露的 6 月采集缺口被六条跨约八天的红灯或绿灯记录覆盖，这六条记录的原始跨度已标为缺失。完整灯态窗口要求四段的六组灯态均有 900 秒已知状态。[作者对灯态数据的说明](https://www.mdpi.com/2306-5729/11/4/68)
- 行人按轨迹首次进入每条官方斑马线区域计数。覆盖合格且未观测到符合规则的轨迹时记 `0`，覆盖不足时在 15 分钟汇总中留空。车流和行人的类别判定使用完整轨迹，属于离线口径。
- 天气用 GeoSphere Austria Freisaal 145 站的小时观测，向过去匹配，采用 60 分钟发布缓冲假设。时刻、周末和假日按 `Europe/Vienna` 标记。

逐月数量见[车流与天气](summary.json)、[历史灯态](historical_signal_summary.json)和[行人](pedestrian_window_summary.json)三个汇总。[数据清单](dataset_manifest.json)记录文件尺寸、行列数和 SHA-256，[原始轨迹索引](raw_tracks_index.json)记录全部日文件的来源、大小和 SHA-256。

## 校验与复现

在仓库根目录校验已入库的汇总文件，无须下载原始轨迹：

```bash
python group_a/scripts/package_sitpet.py --verify
```

从原始数据重建需要 Python 3.9 或以上版本和约 40 GB 的公开轨迹存储空间。下载脚本支持从已保存的数据块续传。使用仓库内的[小时天气 CSV 和请求说明](../../raw/README.md)完成天气匹配。

```bash
python -m pip install -r requirements.txt
python group_a/research/sitpet_three_months/download.py --full
python group_a/research/sitpet_week_validation/signals/download_signals.py
python group_a/research/sitpet_three_months/build.py --full
python group_a/research/sitpet_full_public/match_history_signals.py
python group_a/research/sitpet_full_public/match_pedestrians.py
python group_a/scripts/package_sitpet.py
```

## 数据来源和许可

- Markus Steinmaßl、Karl Rehrl、Timo Vornberger 的 [SIT-PET v1.1](https://zenodo.org/records/19231310) 提供原始轨迹和灯态。项目对原始记录做了筛选、计数、时间汇总和匹配。[数据论文](https://doi.org/10.3390/data11040068)
- GeoSphere Austria 的[小时气象站数据](https://doi.org/10.60669/9bdm-yq93)提供天气观测。项目按预测起点匹配了六项观测值。
- 上述数据及本目录的派生表采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。
