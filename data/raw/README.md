# SIT-PET 原始数据与天气

半年统计和训练用数据见 [SIT-PET v1.1 派生数据](../processed/sitpet_v1_1/README.md)，其中的原始轨迹索引覆盖 181 天。

当前整理的是此前核验的一周。本项目的统计窗口为 2025 年 5 月 26 日 00:00 至 6 月 2 日 00:00（UTC，结束时点不计入）。轨迹按编号首次出现的日期存放，因此另收录了 5 月 25 日的原始文件，以便读取跨午夜的车辆轨迹。

| 目录 | 内容 |
| --- | --- |
| `sitpet/tracks/` | 8 个原始日轨迹文件，保留 `.csv.gz` 压缩格式 |
| `sitpet/signals/` | 官方信号状态、信号位置和场景对应关系，保留发布文件的时间范围 |
| `sitpet/layout/` | 路口示意图、进出口区域和轨迹筛选区域 |
| `sitpet/metadata/` | 官方字段说明、许可、发布记录和场景定义 |
| `weather/freisaal_145/` | Freisaal 145 站的原始 JSON 响应、小时观测 CSV、请求和字段说明。气象观测覆盖 2025 年 1 至 6 月，另含前一天缓冲 |
| `weather/matched/` | `weather_15min.csv` 由小时观测匹配生成，覆盖验证周的 672 个预测起点，并保留观测时间和质量标志 |

天气匹配以 `origin_timestamp_utc` 对应交通表中的预测起点，使用此前的小时观测，并采用一小时的发布缓冲作为离线研究假设。一小时观测可以对应多个 15 分钟起点。

文件大小、SHA-256 校验值和来源地址见 [manifest.json](manifest.json)。交通数据与气象观测分别来自以下来源，均采用 CC BY 4.0 许可。

- [SIT-PET v1.1](https://zenodo.org/records/19231310)
- [GeoSphere Austria 小时气象站数据](https://data.hub.geosphere.at/en/dataset/klima-v2-1h)

## 下载完整文件

轨迹和信号状态文件通过 Git LFS 存储。在仓库根目录运行以下命令即可下载完整内容。

```bash
git lfs install
git lfs pull --include="data/raw/**"
```
