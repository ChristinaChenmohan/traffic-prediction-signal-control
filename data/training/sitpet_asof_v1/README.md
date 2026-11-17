# 共用A3训练包

当前模型训练入口，共10,722行：train 7,031、validation 1,851、test 1,840。时间按UTC固定为1—4月、5月、6月；每行历史与目标都完整位于所属集合。

- `X_<split>_unscaled.csv.gz`：27列已编码、未缩放特征。
- `X_<split>_standardized.csv.gz`：同列顺序，16个计数及2个时刻周期特征使用训练期StandardScaler。
- `y_<split>.csv.gz`：原计数单位的east/west/south/north未来15分钟参考目标。
- `feature_schema.json`：21列业务输入、27列编码特征、顺序及训练期拟合信息。

主输入是车辆历史与日历。历史灯态、行人和天气只保留在独立离线来源/对照中。X/y均以`origin_timestamp_utc`索引，读取后先检查索引一致。

```python
from pathlib import Path
import pandas as pd
data = Path("data/training/sitpet_asof_v1")
X = pd.read_csv(data / "X_train_standardized.csv.gz", index_col=0, parse_dates=True)
y = pd.read_csv(data / "y_train.csv.gz", index_col=0, parse_dates=True)
assert X.index.equals(y.index)
```

文件已发布，不要求建模成员重跑半年轨迹。校验、处理器重建、覆盖限制见[数据准备与交接](../../../docs/data_preparation.md)；完整原始重建见[重建说明](../../../docs/data_rebuild.md)。
