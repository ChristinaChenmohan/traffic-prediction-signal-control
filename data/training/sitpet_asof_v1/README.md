# 共用A3训练包

当前模型训练入口，共10,722行：train 7,031、validation 1,851、test 1,840。时间按UTC固定为1—4月、5月、6月；每行历史与目标都完整位于所属集合。

- `X_<split>_unscaled.csv.gz`：27列已编码、未缩放特征。
- `X_<split>_standardized.csv.gz`：同列顺序，16个计数及2个时刻周期特征使用训练期StandardScaler。
- `y_<split>.csv.gz`：原计数单位的east/west/south/north未来15分钟参考目标。
- `feature_schema.json`：21列业务输入、27列编码特征、顺序及训练期拟合信息。

基线输入是车辆历史与日历。行人和天气各自提供按预测时刻对齐的扩展文件，历史灯态保留在离线来源表。X/y 均以 `origin_timestamp_utc` 为索引，读取后先检查索引一致。

```python
from pathlib import Path
import pandas as pd
data = Path("data/training/sitpet_asof_v1")
X = pd.read_csv(data / "X_train_standardized.csv.gz", index_col=0, parse_dates=True)
y = pd.read_csv(data / "y_train.csv.gz", index_col=0, parse_dates=True)
assert X.index.equals(y.index)
```

建模直接读取已发布的训练包。处理器与覆盖核验见[数据交接](../../../group_a/docs/data_preparation.md)，从半年原始轨迹生成训练表见[重建说明](../../../group_a/docs/data_rebuild.md)。

## 行人和天气扩展特征

两组扩展均覆盖现有 10,722 个预测时刻，训练 7,031 行、验证 1,851 行、测试 1,840 行，全部特征齐全。各组按 `origin_timestamp_utc` 与对应的 X 和 y 一对一对齐。做对照实验时，按需求合并对应分集的扩展列。

[扩展特征生成入口](../../../group_a/scripts/rebuild_extensions.py)从轨迹识别行人首次过街，从气象站匹配预测时刻已可用的观测，并按主输入的时刻写出六张表。[运行命令](../../../group_a/README.md)

| 特征 | 训练 | 验证 | 测试 | 核验说明 |
| --- | --- | --- | --- | --- |
| 行人历史（16 列） | [训练](X_train_pedestrian.csv.gz) | [验证](X_validation_pedestrian.csv.gz) | [测试](X_test_pedestrian.csv.gz) | [计数规则与截断验证](pedestrian_asof_summary.json) |
| 天气（6 列） | [训练](X_train_weather.csv.gz) | [验证](X_validation_weather.csv.gz) | [测试](X_test_weather.csv.gz) | [匹配规则与截断验证](weather_asof_summary.json) |

- **行人**按首次进入斑马线的时段归桶，使用连续 3 个稳定行人点确认，相邻点间隔不超过 500 毫秒。首次进入和类别确认都发生后，再加 200 毫秒模拟延迟才可用。半年回放跨月抽取 24 个时刻截断原始轨迹复算，结果一致。这里的 200 毫秒是档案回放的可用时刻假设。来源目录的完整轨迹行人汇总可用于离线分析及 SUMO 仿真需求。
- **天气**来自 [Freisaal 145 站小时观测](../../raw/weather/freisaal_145/freisaal_hourly_202501_06.csv)，六列依次为气温 `tl`（°C）、相对湿度 `rf`（%）、小时降水量 `rr`（mm）、平均风速 `ff`（m/s）、平均风向 `dd`（°）和站点气压 `p`（hPa）。按 60 分钟发布延迟假设选择预测时刻已可用的最近一条观测，跨月抽取 18 个时刻截断复算，结果一致。
