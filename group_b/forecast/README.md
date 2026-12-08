# Traffic Forecasting

根据过去一小时的车流和日历特征，预测下一段 15 分钟的 12 类转向车流。训练比较线性回归、KNN、决策树、随机森林、XGBoost 和上一窗延续基线。

## 直接运行

在仓库根目录安装依赖后运行：

```text
python group_b/forecast/run.py
```

默认读取 `data/model_data/`，在 `runs/forecast/` 生成 1–4 月训练、5 月验证和 6 月测试的结果。可用 `--data`、`--output` 和 `--workers` 调整输入、输出和并行数。需要单独执行某一步时，在 `run.py` 后加 `prepare`、`train`、`validate` 或 `test`。

## 模型与结果

5 月选中的 [XGBoost](xgb.joblib) 放在本目录，C 组可直接加载。在 Python 中可以导入 `group_b.forecast.run.predict_flows`，传入一行特征即可得到 12 个预测值。准备、训练、验证和测试的实现集中在 `training/`，由 `run.py` 调用。6 月特征可用 `run.py prepare` 生成，在 `runs/forecast/dataset/X_test.csv.gz` 按 UTC 窗口起点读取。

[报告](REPORT.md) 说明数据划分、特征、模型差异和结果。5 月各模型及参数的对比、6 月逐转向指标和实际值与预测值都在 [results/](results/)。
