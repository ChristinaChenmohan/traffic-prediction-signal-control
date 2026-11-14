# 基于短期车流预测的智能交通信号辅助系统

**Short-term Traffic Flow Prediction and Traffic Signal Assistance**

本项目以奥地利萨尔茨堡（Salzburg）的一个信号路口为研究对象，使用 **SIT-PET** 作为主数据集。我们结合历史车流、时间和附近气象站的天气观测，利用传统机器学习预测四个进口未来 15 分钟的车流，并通过 **Blender 三维场景**展示车辆运动、预测结果与信号配时建议。

> 本项目为 AIT201 Applied Machine Learning 课程小组项目，目前处于数据准备阶段，已完成连续一周的四进口车流、信号记录和天气匹配核验。

## 项目介绍

城市路口的车流会随早晚高峰、工作日与周末、天气等因素发生变化。不同方向的通行需求也不总是均衡，因此，提前了解各方向的车流变化，可以为信号灯时间分配提供参考。

SIT-PET 记录了同一路口的交通参与者轨迹和历史信号灯状态。我们根据机动车进入路口的位置统计四个进口的车流，再研究历史车流、时刻、星期和天气能否帮助预测下一时段的车流。

项目将探索如何根据各进口的预测流量提出绿灯时间分配建议，同时兼顾其他进口、行人通行和基本信号切换规则。

最终使用 Blender 制作路口、车辆和红绿灯的三维场景，让观众直观看到各方向的车流变化、模型预测和配时建议之间的关系。预测是否准确，以及建议是否改善通行，将分别评估。

## 项目目标

- 分别预测东、西、南、北四个进口未来 15 分钟的观测车流。
- 将传统机器学习模型与简单预测方法对照，分析预测误差与适用条件。
- 比较加入时间和天气信息前后的预测表现。
- 根据预测结果提出信号配时建议，并用 Blender 展示。
- 完成从数据获取、预处理到模型评估和结果解释的机器学习流程。

## 数据准备

**进度**　已完成 SIT-PET 一周样本的轨迹统计、质量检查和天气匹配。正式训练特征以及训练、验证、测试集将在后续准备。

### 1. 数据集

- **来源**　奥地利萨尔茨堡路口的 SIT-PET v1.1，公开观测期为 2025 年 1 至 6 月，采用 CC BY 4.0 许可。[SIT-PET 数据集](https://zenodo.org/records/19231310)
- **预测目标**　分别预测东、西、南、北四个进口接下来 15 分钟的观测车流。对应列为 `east_target_first_touch`、`west_target_first_touch`、`south_target_first_touch` 和 `north_target_first_touch`。
- **样本数**　一周联合表覆盖 2025 年 5 月 26 日至 6 月 1 日（UTC），共有 **672 行**，每行对应一个 15 分钟时段。其中 **473 行**通过保守的覆盖检查。按过去 1 小时预测随后 15 分钟的设定，有 **423 个**通过连续性检查的候选窗口。
- **特征**　计划使用历史车流、时刻、星期、周末、公共假日和六项天气观测。最终特征数将在建好训练表后确定。

### 2. 数据预处理

- 根据机动车轨迹首次出现在进口区域的时间，按进口和 15 分钟时段汇总，每个轨迹编号计一次。
- 检查各时段的轨迹覆盖情况，对覆盖不足的时段保留空目标值。
- 统一交通与天气的时间基准，在每个预测起点匹配过去的小时天气，并保留数据质量标记。
- 后续构建历史车流特征，并按时间顺序划分训练集、验证集和测试集。

### 3. 文件

以下为本地工作区已有的验证文件。

| 文件 | 说明 |
| --- | --- |
| `research/sitpet_week_validation/raw/` | 一周核验使用的原始轨迹文件，含前一天的缓冲数据 |
| `research/sitpet_week_validation/week_traffic_signal_weather_15min.csv` | 15 分钟车流、信号、天气及质量标记的联合验证表 |
| `research/sitpet_week_validation/traffic/audit_traffic.py` | 四进口轨迹统计与覆盖检查脚本 |
| `research/sitpet_week_validation/join_and_check.py` | 合并并核对车流、信号和天气记录 |
| `research/sitpet_week_validation/joined_summary.json` | 样本数、匹配率和质量检查汇总 |

### 4. 使用方法

安装 pandas。

```bash
pip install pandas
```

在已有验证文件的本地项目根目录运行以下 Python 代码，查看通过覆盖检查的四个进口目标值。

```python
import pandas as pd

data = pd.read_csv("research/sitpet_week_validation/week_traffic_signal_weather_15min.csv")
targets = [
    "east_target_first_touch",
    "west_target_first_touch",
    "south_target_first_touch",
    "north_target_first_touch",
]

print(data.loc[data["valid_target"], ["origin_timestamp_utc", *targets]].head())
```


## 时间与天气信息

天气由 **GeoSphere Austria 的 Salzburg Freisaal 气象站（站号 145）**补充。该站距路口约 **2.2 公里**，提供同期的小时气温、相对湿度、降水量、风速、风向和气压。[GeoSphere Austria 小时气象站数据](https://data.hub.geosphere.at/en/dataset/klima-v2-1h?lang=en)

将轨迹和天气时间统一为 UTC 后，在每个 15 分钟预测起点向过去匹配已结束的小时观测。一周核验采用额外一小时的发布缓冲作为离线研究假设，**672 个预测起点都匹配到了天气**。时刻、星期、周末和公共假日按萨尔茨堡当地时间标记。
