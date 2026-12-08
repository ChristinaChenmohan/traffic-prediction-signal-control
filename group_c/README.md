# Group C · SUMO Validation and Blender

C 组用独立的 6 月需求检验 B 组的 180 秒灵活配时。使用同一批实测入口车辆和行人需求，对照校准后的固定信号方案与动态 SVR 方案。汇报车辆等待、期末排队、北口左转、行人等待、互堵和冲突警告。Blender 展示可读取同一次 SUMO 回放导出的轨迹和灯态。

## 接入 B 组

- [XGBoost](../group_b/forecast/xgb.joblib) 输入 59 个特征，预测下一窗的 12 类转向量。
- [SVR](../group_b/timing/svr.joblib) 结合这些预测和四进口队列，输出四个车辆阶段的绿灯秒数。
- [SUMO 路网与信号映射](../group_b/timing/sumo/) 是 B 组验证时的参考。把校准路网的连接编号映射到同样的相位逻辑后再上线回放。 [放行规则](../group_b/timing/REPORT.md#放行规则)

用 `python group_b/forecast/run.py prepare` 生成 6 月特征。从 `runs/forecast/dataset/X_test.csv.gz` 按 UTC 决策时点取一行，作为 `features`。队列字典包含 `queue_north`、`queue_east`、`queue_south`、`queue_west`。

```python
from group_b.forecast.run import predict_flows
from group_b.timing.run import apply_green_times, choose_green_times

forecast = predict_flows(features)
allocation = choose_green_times(forecast, queues)
apply_green_times(sumo, allocation, signal_map)
```

每 15 分钟重新调用一次。每个仿真步使用 [PedestrianClearance](../group_b/timing/sumo/pedestrians.py) 推进，黄灯时只提速已经在横道上的行人。校准时优先复现北口步道连接处两方向行人能否顺利错身，并记录警告。 [诊断过程](../group_b/timing/REPORT.md#sumo-的步道问题)
