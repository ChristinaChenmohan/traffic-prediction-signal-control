# Traffic Flow Forecasting

预测下一窗 15 分钟的四进口左转、直行和右转流量。1–4 月训练，5 月选模，6 月独立测试。

- `models/` 包含五个模型及上一窗延续基线。
- `pipeline/` 包含特征准备、训练、验证和测试的入口。
从仓库根目录依次运行：

```text
python -m group_b.traffic_flow_forecasting.pipeline.prepare_data --data data/model_data --output runs/forecast
python -m group_b.traffic_flow_forecasting.pipeline.train --output runs/forecast
python -m group_b.traffic_flow_forecasting.pipeline.validate --output runs/forecast
python -m group_b.traffic_flow_forecasting.pipeline.test --output runs/forecast
```

四步使用同一个输出路径，由第一步创建目录。6 月结果写到 `runs/forecast/june_metrics.csv`。

5 月选中 XGBoost，6 月 MAE 为 **4.03 辆/转向/15 分钟**，延续基线为 4.75。详细方法、模型比较和逐方向误差见[车流预测报告](REPORT.md)。
