# SIT-PET 半年交通数据 EDA

本分析使用 SIT-PET v1.1 在奥地利萨尔茨堡路口的 2025 年 1–6 月数据。分析对象是东、西、南、北四个进口每 15 分钟的观测车流。按 UTC 统计各月覆盖率，按萨尔茨堡当地时间分析日内趋势和工作日与周末的差异。

数据来源见[半年数据说明](../../data/processed/sitpet_v1_1/README.md)。完整统计、图表和英文解读见 [EDA Notebook](eda.ipynb)。

本页保留来源数据及9,623个离线窗口的EDA结果。当前建模使用10,722行A3车辆历史与日历训练包，见[数据准备与交接](../docs/data_preparation.md)；本页多数据族相关性不表示灯态、行人和天气已纳入主模型。

## 主要发现

- **覆盖率。** 17,376 个时段都有采集记录，12,213 个达到车流覆盖标准（70.3%），9,623 个预测窗口具备完整的历史车流、天气、历史灯态和行人数据（55.4%）。四个车流目标字段和四条斑马线的计数字段各缺 5,163 条（29.7%）。当地时间 00:00–04:59 的车流有效率为 2.8%，09:00–20:59 为 98.9%。6 月受一次灯态记录中断影响，完整窗口比例降至半年最低的 46.3%。
- **分布与时段规律。** 西进口平均车流最高，为 147.9 辆/15 分钟，南进口最低，为 33.7 辆/15 分钟。箱线图按四分位距规则标出南进口 32 个偏高时段，需结合时段和采集质量判断。样本充足的时段中，四方向合计平均车流在当地时间 16:15 最高，工作日与周末的差距在 07:00 最大。
- **与未来车流的关系。** 11,666 对连续有效时段中，同方向前后 15 分钟车流的相关系数为 0.82–0.92。完整窗口的热图中，历史车流的线性相关最强，行人、灯态和天气次之。这些结果受时段覆盖和日内规律影响。
- **数据泄漏风险。** 9,623 个完整窗口中，有 9,592 个窗口的上一时段至少有一条车辆轨迹在预测起点以后才结束，最长晚 117.7 秒。该发现推动了正式训练包采用截至预测起点已确认的 A3 车辆计数。

## 进入正式模型的处理

1. 来源表保留 15 分钟时间轴与覆盖标记，区分观测零值与缺测。
2. 训练、验证和测试按月份排列，历史一小时和目标 15 分钟均落在同一分集。
3. 主模型使用历史车辆计数和当地日历。按时刻对齐的行人和天气扩展单独交付。[建模数据](../../data/training/sitpet_asof_v1/README.md)

## 复现

在仓库根目录安装依赖并启动 JupyterLab。

```powershell
python -m pip install -r group_a/eda/requirements.txt
python -m jupyterlab
```

打开 [eda.ipynb](eda.ipynb) 后运行全部单元格。Notebook 会读取仓库内的半年数据，将下列图表重新写入 [figures/](figures)。

| 图表 | 内容 |
| --- | --- |
| [missing_values.png](figures/missing_values.png) | 含缺失值的字段、缺失数量及比例 |
| [traffic_distribution.png](figures/traffic_distribution.png) | 四方向车流直方图 |
| [traffic_boxplot.png](figures/traffic_boxplot.png) | 四方向车流箱线图与异常值 |
| [traffic_by_hour.png](figures/traffic_by_hour.png) | 当地时间 24 小时车流趋势 |
| [weekday_weekend.png](figures/weekday_weekend.png) | 工作日与周末的逐小时车流对比 |
| [correlation_heatmap.png](figures/correlation_heatmap.png) | 历史车流、天气、历史灯态和行人与未来车流的相关性 |
| [past_future_scatter.png](figures/past_future_scatter.png) | 同方向前后 15 分钟车流散点图 |
