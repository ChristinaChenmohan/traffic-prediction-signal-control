# 智能交通信号辅助系统

**Short-term Traffic Flow Prediction and Traffic Signal Assistance**

本项目使用奥地利萨尔茨堡信号路口的 **SIT-PET v1.1** 数据，以**过去一小时的四进口车辆历史和当地日历信息**预测东、西、南、北未来15分钟的观测车流。预测结果用于研究信号配时建议，并通过 **Blender 三维场景**展示车辆运动、预测和配时之间的关系。

历史灯态、行人计数和天气已保留在来源数据中，作为**离线扩展与对照**。它们暂不进入主模型，待各自的输入可用时间得到验证后再评估加入。

## 项目目标

- 用四段15分钟车辆历史和日历预测四进口下一段15分钟的观测车流。
- 将传统机器学习模型与持续性等简单方法对照，分析整体及各方向误差。
- 根据预测结果、场景当前状态及信号切换和行人约束提出配时建议。
- 使用Blender展示，并分别评价预测与场景中的控制效果。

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
