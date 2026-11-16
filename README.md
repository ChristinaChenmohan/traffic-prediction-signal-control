# 智能交通信号辅助系统

**Short-term Traffic Flow Prediction and Traffic Signal Assistance**

本项目以奥地利萨尔茨堡（Salzburg）的一个信号路口为研究对象，使用 **SIT-PET** 作为主数据集。我们将历史车流、历史灯态、行人计数、天气和时间信息一起输入机器学习模型，预测四个进口未来 15 分钟的车流，并通过 **Blender 三维场景**展示车辆运动、预测结果与信号配时建议。

## 项目介绍

城市路口的车流会随早晚高峰、工作日与周末、天气等因素发生变化。不同方向的通行需求也不总是均衡，因此，提前了解各方向的车流变化，可以为信号灯时间分配提供参考。

SIT-PET 记录了同一路口的车辆、行人轨迹和历史信号灯状态。我们按 15 分钟统计四进口机动车流量和四条斑马线的行人轨迹，再把历史车流、灯态、行人、时刻和天气对齐到下一时段的车流目标。

项目将探索如何根据各进口的预测流量提出绿灯时间分配建议，同时兼顾其他进口、行人通行和基本信号切换规则。

最终使用 Blender 制作路口、车辆和红绿灯的三维场景，让观众直观看到各方向的车流变化、模型预测和配时建议之间的关系。预测是否准确，以及建议是否改善通行，将分别评估。

## 项目目标

- 利用过去一小时的车流、灯态和行人计数，以及预测起点匹配到的天气和时间信息，分别预测东、西、南、北四个进口接下来 15 分钟的观测车流。
- 将传统机器学习模型与简单预测方法对照，分析预测误差与适用条件。
- 根据预测结果提出信号配时建议，并用 Blender 展示。
- 完成从数据获取、预处理到模型评估和结果解释的机器学习流程。

## 数据准备

### 1. 数据集

- **来源**　奥地利萨尔茨堡路口的 SIT-PET v1.1，公开观测期为 2025 年 1 至 6 月，采用 CC BY 4.0 许可。[SIT-PET 数据集](https://zenodo.org/records/19231310)
- **预测目标**　分别预测东、西、南、北四个进口接下来 15 分钟的观测车流。对应列为 `east_target_first_touch`、`west_target_first_touch`、`south_target_first_touch` 和 `north_target_first_touch`。
- **样本数**　2025 年 1 月 1 日至 6 月 30 日（UTC）一共 **17,376 个** 15 分钟时段，包含 **10,722 个**车流和天气候选窗口，其中 **9,623 个**窗口的历史灯态和行人数据也完整。[半年数据与复核说明](data/processed/sitpet_v1_1/README.md)
- **输入**　过去一小时的四进口车流、六组历史灯态和四条斑马线行人计数，以及预测起点匹配到的六项天气和当地日历信息。

### 2. 数据预处理

- 根据机动车轨迹首次出现在进口区域的时间，按进口和 15 分钟时段汇总，每个轨迹编号计一次。
- 检查各时段的轨迹覆盖情况，对覆盖不足的时段保留空目标值。
- 统一交通与天气的时间基准，在每个预测起点匹配过去的小时天气，并保留数据质量标记。
- 训练和评估时按时间顺序划分训练集、验证集和测试集。

### 3. 安装和读取训练数据

**时间口径更新（2026-11-16）**：下方读取的9,623行表是离线来源/对照窗口。两轮轨迹试验后，主方案已冻结为A3前缀车辆确认、按`available_at`查询历史，主模型先用车辆历史与日历。[最终时间口径方案](experiment/docs/final_data_timing_solution.md) · [第二轮试验协议](experiment/docs/online_counting_v2.md)。半年as-of主训练表尚未生成；现有9,546行/147特征缓冲版保留为独立离线对照，勿将两者混为已通过实时验收的同一数据集。

只使用处理好的训练表时，可以跳过 Git LFS 下载。在 Git Bash、macOS 或 Linux 中可按以下步骤操作。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/ChristinaChenmohan/traffic-prediction-signal-control.git
cd traffic-prediction-signal-control
python -m pip install -r requirements.txt
python scripts/package_sitpet.py --verify
```

使用 PowerShell 克隆时，先执行 `$env:GIT_LFS_SKIP_SMUDGE = '1'`，再运行 `git clone`。已克隆的队友可以直接在项目根目录安装依赖、校验数据并读取压缩训练表。

```python
import pandas as pd

windows = pd.read_csv("data/processed/sitpet_v1_1/training_windows_with_pedestrians.csv.gz")
print(windows.shape)
```

### 4. 从原始数据复现

原始轨迹和信号记录可通过现有脚本从官方发布下载。半年小时天气 CSV、请求参数和路口区域文件已在仓库中。[原始数据来源](data/raw/README.md) · [完整重建步骤](data/processed/sitpet_v1_1/README.md#校验与复现)

## 时间与天气信息

天气由 **GeoSphere Austria 的 Salzburg Freisaal 气象站（站号 145）**补充。该站距路口约 **2.2 公里**，提供同期的小时气温、相对湿度、降水量、风速、风向和气压。[GeoSphere Austria 小时气象站数据](https://data.hub.geosphere.at/en/dataset/klima-v2-1h?lang=en)

将轨迹和天气时间统一为 UTC 后，在每个 15 分钟预测起点向过去匹配已结束的小时观测。半年数据沿用一小时的发布缓冲假设，**17,376 个预测起点都匹配到了天气**。时刻、星期、周末和公共假日按萨尔茨堡当地时间标记。
