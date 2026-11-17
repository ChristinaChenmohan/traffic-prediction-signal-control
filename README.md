# 智能交通信号辅助系统

**Short-term Traffic Flow Prediction and Traffic Signal Assistance**

本项目使用奥地利萨尔茨堡信号路口的 **SIT-PET v1.1** 数据，以**过去一小时的四进口车辆历史和当地日历信息**预测东、西、南、北未来15分钟的观测车流。预测结果用于研究信号配时建议，并通过 **Blender 三维场景**展示车辆运动、预测和配时之间的关系。

历史灯态、行人计数和天气已保留在来源数据中，作为**离线扩展与对照**。它们暂不进入主模型，待各自的输入可用时间得到验证后再评估加入。

## 1. 项目介绍

我们想做一个能够**提前预测车流，并给出红绿灯配时建议**的智能路口系统。

简单来说，系统先根据过去一小时的交通情况，预测接下来 15 分钟各方向会有多少车，再尝试调整绿灯时间，看看能不能让整个路口更顺畅。

项目主要包括四部分：

**数据处理 → 车流预测 → 信号配时建议 → 仿真与三维展示**

## 2. 数据来源

我们使用奥地利萨尔茨堡一个真实四进口路口的 [SIT-PET v1.1 数据集](https://zenodo.org/records/19231310)。

目前已经整理了 **2025 年 1–6 月**的交通数据，包括：

- **车辆轨迹**：统计东、西、南、北四个进口的车流。
- **历史信号灯状态**：记录各信号组的红灯、绿灯、黄灯等持续时间。
- **行人信息**：统计四条斑马线的行人流量。
- **天气数据**：匹配附近气象站的气温、降水、风速等信息。
- **时间信息**：时刻、星期、周末及节假日。

经过数据质量筛选，目前得到 **9,623 个完整预测窗口**，用于后续机器学习实验。

## 3. 交通流预测

我们的目标是预测**未来 15 分钟四个进口的车流量**。

例如，现在是 11:00，模型会利用：

- 10:00–11:00 的历史车流
- 过去一小时的信号灯状态
- 历史行人流量
- 当前可获得的天气与时间信息

预测 11:00–11:15 东、西、南、北四个进口分别会有多少辆车。

我们会使用传统机器学习模型，并与简单预测方法比较，例如直接把上一时段的车流当作下一时段的预测值。

同时，也会比较加入天气、信号灯和行人信息后，预测效果有没有改善。

## 4. 信号配时建议

得到预测车流后，系统会尝试给不同方向分配更合理的绿灯时间。

例如：

原本东西向绿灯 30 秒、南北向 30 秒。如果预测发现东西向车流明显增加，系统可能建议调整成：

- 东西向：35 秒
- 南北向：25 秒

这只是一个简化示例。实际配时还需要考虑不同转向能否同时放行、行人过街时间、黄灯和全红间隔等安全约束。

**系统给出的是待验证的配时建议，而不是直接认定这种调整一定更好。**

## 5. 仿真与效果评估

我们计划使用 **SUMO** 交通仿真工具，比较原始配时和预测辅助配时的表现。

两组实验使用相同的车辆到达时间、行驶路线和初始条件，只改变信号配时。

主要比较：

- **平均等待时间**：车辆是否等得更少？
- **排队长度**：有没有某个方向变得更堵？
- **车辆通过量**：同样时间内通过了多少辆车？
- **剩余排队车辆**：仿真结束时还有多少车没有通过？

我们会分别评价**车流预测准确率**和**信号配时的仿真效果**，避免把预测准确等同于交通改善。

## 6. Blender 三维展示

最后使用 **Blender** 展示一个可视化的智能路口。让用户查看预测结果、调整参数，并直观比较不同配时方案。

## 7. 项目流程

```text
SIT-PET + 天气数据
        ↓
数据清洗 EDA与预处理
        ↓
特征工程与模型训练
        ↓
未来 15 分钟车流预测
        ↓
生成信号配时建议
        ↓
SUMO 仿真与效果评估
        ↓
Blender 三维可视化
```

## 8. 预期成果

最终希望完成一个从真实交通数据到智能信号辅助决策的完整机器学习项目，包括：

- 四进口短期车流预测模型
- 不同特征组合与模型的性能对比
- 基于预测车流的信号配时建议
- SUMO 仿真效果评估
- Blender 三维演示



## 当前共用训练数据

训练包位于 [`data/training/sitpet_asof_v1/`](data/training/sitpet_asof_v1/README.md)，已随Git提交，覆盖2025年1—6月（UTC）。

| 集合 | 月份 | 样本数 |
| --- | --- | ---: |
| 训练 | 1—4月 | 7,031 |
| 验证 | 5月 | 1,851 |
| 测试 | 6月 | 1,840 |
| 合计 | 半年 | **10,722** |

每个起点有16个车辆历史计数和5个日历业务字段，编码后为 **27个模型特征**。四个标签依次为`east_target_first_touch`、`west_target_first_touch`、`south_target_first_touch`、`north_target_first_touch`，保持原计数单位。历史和目标区间完整落在各自集合内；处理器只在训练集拟合。

机动车采用冻结的 **A3连续三点确认**，相邻间隔不超过500ms。按首次入区时间归桶、按`available_at <= 预测起点`查询历史，迟确认不会回写过去的输入。

## 安装、核验与读取

在仓库根目录执行；依赖同时包含预处理和Notebook运行环境：

```powershell
python -m pip install -r requirements-notebook.txt
python -m traffic_preprocessing.asof --stage verify
```

该命令校验共用训练表，重建并验证训练期处理器，不启动原始数据下载。产物位于Git忽略的`data/preprocessed/sitpet_asof_handoff_v1/`。有本地周期缓存时会追加覆盖核验；没有缓存时明确记录未执行该项检查。

```python
from pathlib import Path
import pandas as pd

data = Path("data/training/sitpet_asof_v1")
X_train = pd.read_csv(data / "X_train_standardized.csv.gz", index_col=0, parse_dates=True)
y_train = pd.read_csv(data / "y_train.csv.gz", index_col=0, parse_dates=True)
assert X_train.index.equals(y_train.index)
```

线性、KNN等模型可读取`standardized`版本；树模型可读取`unscaled`版本。模型输入已编码为27列，再次变换业务输入时应使用21列原业务字段和同版本处理器。

## 文档与目录

| 位置 | 用途 |
| --- | --- |
| [数据准备与交接](docs/data_preparation.md) | 主流程、严格接口、时间覆盖与验收边界 |
| [完整重建](docs/data_rebuild.md) | 有需要时从181个原始分区重建半年事件与训练表 |
| [主流程Notebook](notebooks/preprocessing/01_asof_preprocessing.ipynb) | 已执行的A3数据核验、案例、处理器复现及图表 |
| [Notebook目录](notebooks/README.md) | 主流程与旧离线对照分开存放，三种交付形式由同一源码生成 |
| [`traffic_preprocessing/`](traffic_preprocessing/README.md) | A3提取、训练表构建、覆盖检查及交接接口 |
| [`data/`](data/README.md) | 共用训练包、来源派生表、原始来源与本地生成数据 |
| [`eda/`](eda/README.md) | 组员负责的来源数据EDA |
| [`experiment/`](experiment/README.md) | 两轮规则试验、3月复核、类别抽查与冻结证据 |
| [`research/`](research/README.md) | 来源数据重建脚本、下载索引和基础审计 |
| [旧缓冲版说明](docs/offline_baseline.md) | 9,546行/147特征的独立离线对照 |

重新执行主流程Notebook：

```powershell
python scripts/build_preprocessing_notebook.py --execute
```

测试与已发布试验证据校验。全套回归包含旧缓冲版的产物检查，首次运行先生成该本地对照输出：

```powershell
python -m traffic_preprocessing
python -m unittest discover -s tests -v
python -m unittest discover -s experiment/tests -v
python experiment/verify_reports.py
python scripts/package_sitpet.py --verify
```

## 数据范围与结果解释

200ms处理延迟是档案回放假设，实际接收日志尚未验证。发布训练包的历史覆盖沿用事后档案标记；新增`query_history_asof`仅根据起点前已模拟接收的周期判断覆盖。当前本地缓存支持核验5,130个起点、82,080个历史计数，结果一致；其余5,592个起点尚未完成该覆盖核验，不能称全半年实时可用性已经通过。

公开轨迹经过空间筛选，完整轨迹参考也不是人工真值。目标是已发布观测轨迹的进口首触计数，不等于完整上游需求或排队长度。五月参与过规则选择，六月一日及半年来源EDA已有接触，六月是时间留出，不是完全未接触的盲测。场景中的效果另行评价。

## 来源与许可

- 主数据：[SIT-PET v1.1](https://zenodo.org/records/19231310)，公开半年轨迹及灯态，采用CC BY 4.0；详见[原始来源清单](data/raw/README.md)。
- 离线天气扩展：GeoSphere Austria Freisaal 145站同期小时观测；来源请求和发布时间假设保留在原始及派生数据说明中。
- 来源派生表中的9,623个多数据族窗口，以及旧9,546行缓冲版用于离线对照。主模型使用本页指定的10,722行A3共用训练包。
