# 短时车流预测与自适应信号配时

如果提前知道接下来 15 分钟各个进口会来多少车，路口能不能少排一点队？我们用奥地利萨尔茨堡一个信号路口的 SIT-PET 轨迹数据来做这个实验。项目从原始车辆轨迹出发，识别东、西、南、北四个进口的左转、直行和右转，用过去一小时的观测预测下一窗车流，再根据预测量和已经排队的车辆选择绿灯方案。配时效果用 SUMO 在同一批车辆和行人需求下比较，后续由 C 组用留出的 6 月数据检验并制作回放。 [SIT-PET 数据介绍](https://www.salzburgresearch.at/publikation/sit-pet-long-term-multimodal-traffic-trajectory-data-with-pet-based-interaction-events-at-a-signalized-intersection/)

**项目有两个模型。** XGBoost 预测各方向会来多少车，SVR 估计不同绿灯方案下会等多久。两者每 15 分钟接力一次。比如到 10:00，先预测 10:00–10:15 的 12 类车流，再结合 10:00 的排队状态选配时。到 10:15，下一轮会把还没走完的队列算进去。

```mermaid
flowchart LR
    raw["SIT-PET 原始轨迹"] --> turns["A 组：识别并汇总 12 类转向"]
    turns --> forecast["B 组：预测下一段 15 分钟车流"]
    forecast --> timing["B 组：从候选方案中选择绿灯时长"]
    queue["当前四个进口的排队"] --> timing
    timing --> replay["SUMO：在相同历史到达需求下比较等待和排队"]
    turns --> replay
    replay --> queue
```

## A 组 · 从轨迹重建转向车流

我们重新处理了 **2025 年 1–6 月的 181 天轨迹**。先用进口、中央区和出口的地理围栏识别逐车转向，再按首次入口时间汇总为 15 分钟计数。发布的数据同时保留了逐车记录、窗口质量、行人过街人数和日历信息，供预测和仿真使用。

北侧是重点。部分车辆已经被观察到进入中央区，随后缺少稳定的出口点。我们检查了指向东出口的短尾迹、短时间断点和孤立坐标跳点，只在有额外证据时修订转向。北进口的左、直、右转分类覆盖率从 **77.46% 提高到 82.70%**。北侧渠化道在主路口入口前分流，因此本项目中的右转计数以主路口观测范围为准。 [数据报告](data/REPORT.md) · [原始轨迹处理与重建方法](data/preprocessing/README.md)

## B 组 · 车流预测

输入包括过去一小时、四个历史窗口的 **48 个转向计数**，以及 **11 个日历特征**。历史计数只纳入预测时刻已经有证据确认的转向。模型在每次决策时输出下一段 15 分钟的 12 个转向流量。

我们对比了线性回归、KNN、决策树、随机森林和 XGBoost，并以「延续上一窗车流」为基线。采用按月份留出的评估方式，**1–4 月训练 7,031 窗，5 月验证 1,851 窗，6 月测试 1,840 窗**。

5 月验证选中 **XGBoost**。6 月的平均绝对误差为 **4.03 辆/转向/15 分钟**，比基线 **4.75** 低 **15.18%**。随机森林在 6 月的误差为 **3.99**，略低于 XGBoost。最终采用的模型仍按 5 月验证结果确定。 [模型、特征和完整评分](group_b/traffic_flow_forecasting/REPORT.md)

## B 组 · 用预测做信号配时

接下来要解决的是分绿灯的问题。某个方向虽然预计来车多，路口也要同时考虑其他进口的队列、转向冲突和行人过街。我们在简化 SUMO 路网中设定 **150 秒信号周期**，安排分组过街、行人清空、右转和保护左转。模型每 15 分钟比较 **9 套可行的绿灯时长**，以整段车辆停等和窗口结束时还剩多少车为评价目标。

2–4 月的 SUMO 回放生成了 **32,616 条候选方案训练记录**。5 月再用 **422 个小时、1,266 个评估窗口**，比较岭回归、KNN、SVR、随机森林、XGBoost 和同样放行规则下的固定配时。

**SVR 的综合成本最低。** 对比固定配时，车辆停等量按计划到达车数折算从 **174.74 秒/辆降到 157.83 秒/辆**，减少 **9.7%**。每窗期末平均排队从 **60.64 辆降到 52.77 辆**，减少 **13.0%**。行人等待从 68.88 秒/人降至 68.54 秒/人。这些是 5 月简化路网的仿真结果。 [信号规则、成本定义和完整对比](group_b/signal_timing_optimization/REPORT.md)

## C 组 · 6 月仿真验证与展示

C 组接手的是独立的 **6 月配时检验**。在校准后的路网上，让固定配时和 SVR 面对相同的 6 月实测入口需求和行人需求。SVR 仍使用每个决策时点的车流预测及自己方案下的当前队列。最后对比车辆等待、期末排队、行人等待和冲突告警，再把同一次 SUMO 仿真的车辆轨迹和灯态带到 Blender 并排演示。

目前已完成 **6 月车流预测测试**和 **5 月配时模型选型**。6 月配时验证和 Blender 展示预留在 C 组目录。 [C 组交接与验证说明](group_c/README.md)

C 组可以直接读取两份[已训练好的定版模型](group_c/README.md#使用已训练好的-b-组模型)。

## 复现

车流预测和配时使用 **Python 3.10**、**SUMO 1.28.0**。在仓库根目录安装依赖：

```text
python -m pip install -r requirements.txt
```

1. [车流预测](group_b/traffic_flow_forecasting/README.md) · 依次执行数据准备、训练、5 月验证和 6 月测试。月度 ZIP 已放在 `data/model_data/`。
2. [信号配时](group_b/signal_timing_optimization/README.md) · 读取训练好的预测模型，准备 SUMO 场景，再进行试跑、训练和验证。
3. **独立计数实验** · 可直接运行 `python -m experiment.verify_reports` 核验发布报告。完整复跑的专用环境和文件准备见[实验说明](data/experiment_data/README.md)。

每个步骤通过 `--output` 指定输出位置。文档以 `runs/forecast/` 和 `runs/timing/` 为例，模型、结果和仿真日志会写入这些目录。

## 仓库导航

- [data/](data/README.md) · 月度成品数据、原始轨迹处理代码及实验参考数据。
- [group_b/traffic_flow_forecasting/](group_b/traffic_flow_forecasting/README.md) · 车流模型与数据准备、训练、验证、测试入口。
- [group_b/signal_timing_optimization/](group_b/signal_timing_optimization/README.md) · 配时模型、SUMO 路网、相位和仿真入口。
- [group_c/](group_c/README.md) · 6 月仿真验证与 Blender 演示交接。
- [experiment/](experiment/README.md) · 独立车辆计数实验、协议和发布结果。 [复现环境](data/experiment_data/README.md)

## 数据来源与许可

SIT-PET 由 Markus Steinmaßl、Karl Rehrl 和 Timo Vornberger 发布。仓库中的月度数据包由公开轨迹加工而来，包含本项目的转向修订、汇总及质量标记。原始数据按 CC BY 4.0 使用，代码许可见 MIT License。 [数据发布页](https://zenodo.org/records/19231310) · [数据说明及许可](data/experiment_data/raw/sitpet/metadata/LICENSE.md) · [项目代码许可](LICENSE)
