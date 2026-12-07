# Group C · Simulation Validation and Visualization

本目录预留给 C 组的 6 月验证和演示。校准实际路口的 SUMO 路网后，接入 B 组的 XGBoost 车流预测与 SVR 配时。在同一批 6 月入口需求下比较动态配时与固定配时，记录车辆等待、期末排队、行人等待和冲突告警。

## 使用已训练好的 B 组模型

- [XGBoost](../group_b/traffic_flow_forecasting/artifacts/xgb.joblib) 输出下一窗 12 类流量。
- [SVR](../group_b/signal_timing_optimization/artifacts/svr.joblib) 用这 12 个流量和当前队列选择绿灯方案。

从仓库根目录按[车流预测说明](../group_b/traffic_flow_forecasting/README.md)运行数据准备。回放时，`features_for_window` 是当前预测时点的一行特征表，`queues` 是四个进口的当前队列字典，键为 `queue_north`、`queue_east`、`queue_south` 和 `queue_west`。

```python
import joblib

from group_b.traffic_flow_forecasting.pipeline.common import run_predict
from group_b.signal_timing_optimization.pipeline.apply_timing import choose_plan

forecast_model = joblib.load("group_b/traffic_flow_forecasting/artifacts/xgb.joblib")
features = features_for_window[forecast_model["features"]]
prediction = run_predict(forecast_model, features)[0]
forecast = dict(zip(forecast_model["targets"], prediction))
program_id = choose_plan(forecast, queues)
```

`program_id` 对应 B 组候选信号方案中的编号。接到 C 组校准后的路网时，按实际路网的信号连接映射相位。

完成后将本次使用的 SUMO 配置、验证入口、结果汇总和 Blender 演示说明放在这里。 [配时方法和 5 月结果](../group_b/signal_timing_optimization/REPORT.md)
