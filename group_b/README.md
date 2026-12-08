# B 组 · 车流预测与信号配时

B 组做了两个连起来的实验。第一个回答「下一段 15 分钟，四个进口各有多少左转、直行、右转车辆？」第二个把这个预测和**现在还排着多少车**一起交给配时模型，决定接下来怎么分绿灯。

## 车流预测

把过去 60 分钟拆成四个窗口，加上日历特征，预测下一窗的 12 类转向流量。用 1–4 月训练、5 月选模，**XGBoost** 在验证中入选。6 月独立测试平均绝对误差 **4.03 辆/转向/15 分钟**，较上一窗延续基线下降 **15.18%**。 [车流报告](forecast/REPORT.md) · [5 月模型排名](forecast/results/may_ranking.csv)

## 信号配时

每次用 **12 个预测车流和四个进口的当前队列**，评估四个车辆阶段的绿灯秒数组合。选出后按 **180 秒周期**执行五轮，下一个 15 分钟再更新。我们用 2–4 月的 SUMO 仿真结果训练五个模型，在同一批 5 月路况回放对比。**SVR** 综合第一，平均等待 **60.91 秒/辆**，北口左转期末平均剩 **6.06 辆**。 [放行规则与配时报告](timing/REPORT.md) · [5 月全量排名](timing/results/may_model_comparison.csv)

## 复现、交接和画图

- **复现**：先运行 `python group_b/forecast/run.py`，再运行 `python group_b/timing/run.py`。 [车流运行说明](forecast/README.md) · [配时运行说明](timing/README.md)
- **C 组接入**：可加载两份成品模型。6 月车流测试已经完成，6 月配时验证由 C 组完成。 [XGBoost](forecast/xgb.joblib) · [SVR](timing/svr.joblib) · [C 组接口](../group_c/README.md)
- **预测图表**：可以按方向比较误差，也可以画预测值与实测值的时序。 [6 月分方向误差](forecast/results/june_metrics.csv) · [逐窗预测和实测](forecast/results/june_predictions.csv)
- **配时图表**：可以对比模型平均等待、画北左队列变化和每个窗口的绿灯分配。 [逐窗绿灯、等待和排队](timing/results/may_rollouts_15min.csv) · [行人警告](timing/results/pedestrian_warnings.csv)
