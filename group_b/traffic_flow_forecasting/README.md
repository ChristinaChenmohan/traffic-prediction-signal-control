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

### C 组直接使用

定版模型在 [artifacts/xgb.joblib](artifacts/xgb.joblib)。安装项目依赖后，用 `joblib.load()` 加载。供应 59 个特征时按模型包的 `features` 列顺序传入，12 列预测按 `targets` 顺序输出。预测的负值按训练评估口径截为 0。6 月特征可以只运行上面的第一条准备命令，从生成的 `runs/forecast/dataset/X_test.csv.gz` 按 UTC 时间读取。 [两阶段接法](../../group_c/README.md)

5 月选中 XGBoost，6 月 MAE 为 **4.03 辆/转向/15 分钟**，延续基线为 4.75。详细方法、模型比较和逐方向误差见[车流预测报告](REPORT.md)。
