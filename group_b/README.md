# B 组 · 车流预测与信号配时

**复现实验**：先运行 `python group_b/forecast/run.py`，再运行 `python group_b/timing/run.py`。车流预测提供下一段 15 分钟的 12 类转向车流，配时再结合四个进口的当前队列分配绿灯。

## 车流预测

- [怎么跑](forecast/README.md) · [实验报告](forecast/REPORT.md)
- [XGBoost 成品模型](forecast/xgb.joblib) · [5 月模型排名](forecast/results/may_ranking.csv)
- [6 月分方向误差](forecast/results/june_metrics.csv) · [画图用的逐窗预测与实测](forecast/results/june_predictions.csv)

## 信号配时

- [怎么跑](timing/README.md) · [放行规则、全量结果和行人问题](timing/REPORT.md)
- [SVR 成品模型](timing/svr.joblib) · [5 月全量模型排名](timing/results/may_model_comparison.csv)
- [画图用的逐窗绿灯、等待和排队](timing/results/may_rollouts_15min.csv) · [行人警告](timing/results/pedestrian_warnings.csv)

只做 6 月验证时可直接使用上述成品模型。 [C 组接入说明](../group_c/README.md)
