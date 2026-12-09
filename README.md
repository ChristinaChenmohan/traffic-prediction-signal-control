# 短时车流预测与自适应信号配时

如果提前知道接下来 15 分钟各个方向会来多少车，能不能重新分配绿灯，让路口少等车、少积压？我们用奥地利萨尔茨堡一个信号路口的 SIT-PET 轨迹来做这个实验。项目从逐车轨迹开始，经过转向识别、车流预测和信号配时，最后在 SUMO 里用记录到的到达需求检验选出的配时。

## 整体架构

```mermaid
flowchart LR
    raw["SIT-PET 逐车轨迹"] --> data["A 组：识别转向、修复轨迹、汇总成窗"]
    data --> history["过去 60 分钟车流和日历特征"]
    history --> forecast["B 组：XGBoost 预测未来 15 分钟的 12 类车流"]
    forecast --> timing["B 组：SVR 估算配时成本，搜索四项绿灯秒数"]
    queue["决策时四个进口的排队"] --> timing
    timing --> replay["SUMO：按选出的秒数回放"]
    data --> arrivals["逐车入口时刻与行人需求"]
    arrivals --> replay
    replay --> queue
    replay --> review["等待、期末排队与行人表现"]
    review --> handoff["C 组：6 月独立验证与 Blender 展示"]
```

以 **10:00** 为例，车流模型用过去一小时和日历特征预测 10:00–10:15 的需求。配时模型再结合 **10:00 已经排着的车**，给四个车辆阶段分配绿灯。10:15 到了，新一轮会读取上一窗留下的队列。SUMO 评估时，每个模型面对同一批历史到达需求，比较执行各自配时后形成的等待和队列。

## A 组 · 从原始轨迹做出可用的车流数据

旧数据处理只保留直行。我们用 **2025 年 1–6 月**的原始轨迹重新识别四个进口的左转、直行和右转，得到 **12 类转向车流**。车辆按首次进入进口的时间归入 15 分钟窗。交付的数据同时包含逐车转向、窗口质量、行人过街人数和日历信息，分别供预测和仿真使用。

北进口是数据修订重点。一些车辆进入中央区后缺少稳定出口点，我们核查了指向东出口的短尾迹、短时间断点和孤立跳点，只在有附加证据时恢复转向。**北进口分类覆盖率从 77.46% 提高到 82.70%，全路口达到 91.03%**。北侧渠化道在观测入口之前分流，主路口数据里的北进口右转本来就少。 [数据处理和覆盖率报告](data/REPORT.md) · [A 组 EDA 数据](data/eda/README.md)

### Exploratory Data Analysis

The January–June 2025 SIT-PET analysis covers 12 turning movements across four approaches. **12,215 of 17,376** 15-minute windows passed vehicle observation checks (**70.30%**), with the lowest availability overnight. The west approach had the highest classified flow in valid windows, and trajectory repairs raised junction-wide turn classification coverage from **87.30% to 91.03%**. [Full EDA report](data/eda/EDA_REPORT.md)

[Window availability](data/eda/figures/01_window_availability.png) · [Turning movements](data/eda/figures/02_turning_movements.png) · [Daily traffic profiles](data/eda/figures/03_daily_profiles.png) · [Classification coverage](data/eda/figures/04_classification_coverage.png) · [Approved turn repairs](data/eda/figures/05_approved_repairs.png)

## B 组 · 先预测车流，再给绿灯分秒数

### 车流预测：接下来各方向会来多少车

每次预测输入 **48 个历史转向计数**和 **11 个日历特征**，输出下一窗 12 类车流。特征只使用预测时刻已经有证据确认的历史转向。我们用 **1–4 月训练、5 月选型、6 月独立测试**，对比线性回归、KNN、决策树、随机森林、XGBoost，以及“延续上一窗车流”的基线。

**XGBoost 在 5 月验证中入选。** 6 月测试的平均绝对误差为 **4.03 辆/转向/15 分钟**，比延续基线的 **4.75** 低 **15.18%**。随机森林在 6 月略好，误差为 **3.99**，交接模型按 5 月预先定下的选型结果使用 XGBoost。 [车流报告](group_b/forecast/REPORT.md) · [6 月测试指标](group_b/forecast/results/june_metrics.csv)

### 信号配时：预测到了以后，每个方向给多少秒

信号按 **180 秒**循环，一个 15 分钟窗执行五轮。车辆按确定的相位顺序放行，两组行人分别有 **10 秒绿灯和 5 秒清空黄灯**，保护左转独立放行，右转遇到冲突行人要让行。扣除行人时段和车辆换灯时间，四个可调车辆阶段共分 **126 秒**；各阶段的上限依次是 **48、45、52、40 秒**。SVR 对可行的秒数组合估算成本，系统按秒搜索，找出这一窗要用的组合。

我们用 **2–4 月的 54,360 条 SUMO 仿真记录**训练 MLP、KNN、SVR、随机森林和 XGBoost，再用 **5 月 422 个小时、1,266 个评估窗口**比较累计车辆等待和期末排队。**SVR 综合第一**，全路口平均等待 **60.91 秒/辆**，期末平均排队 **22.47 辆**，其中北口左转平均剩 **6.06 辆**。这些数字来自同一简化路网下的五模型对比。 [配时规则与报告](group_b/timing/REPORT.md) · [全量模型排名](group_b/timing/results/may_model_comparison.csv)

## C 组 · 用 6 月路况做独立配时验证

目前已完成 **6 月车流预测测试**和 **5 月配时模型选型**，已训练好的 [XGBoost](group_b/forecast/xgb.joblib) 和 [SVR](group_b/timing/svr.joblib) 可直接接入。C 组负责校准 SUMO 路网，在同一批 **6 月实测到达需求**下比较动态配时和校准后的固定配时，并用回放轨迹和灯态制作 Blender 演示。

B 组回放还发现，北口步道连接处有双向行人迎面卡住的情况。仓库保留了对应警告和逐秒轨迹，供 C 组校准步道时复查。 [C 组交接与接入说明](group_c/README.md) · [行人警告诊断](group_b/timing/REPORT.md#sumo-的步道问题)

## 仓库结构

- [data/](data/README.md) 放 1–6 月成品数据、轨迹处理代码和独立实验的参考数据。
- [group_b/forecast/](group_b/forecast/README.md) 放车流预测的代码、XGBoost 成品模型和对比结果。
- [group_b/timing/](group_b/timing/README.md) 放配时的代码、SUMO 路网和放行规则、SVR 成品模型和回放结果。
- [group_c/](group_c/README.md) 放 6 月独立验证与展示的交接说明。
- [experiment/](experiment/README.md) 只保留历史实验中与预测时间截断、事件时间和可用时间相关的核心示例、测试及证据摘要。 [旧实验辅助资料](data/experiment_data/README.md)

## 复现

从仓库根目录使用 Python 3.10。依赖包含 SUMO 1.28.0 和 libsumo。

```text
python -m pip install -r requirements.txt
python group_b/forecast/run.py
python group_b/timing/run.py
```

先完成预测，再用预测产物复跑配时。默认输出分别在 `runs/forecast/` 和 `runs/timing/`。配时可以加 `--sample` 先做小批验证。发布的结果、画图数据和成品模型从 [B 组说明](group_b/README.md) 进入。

## 数据与许可

SIT-PET 由 Markus Steinmaßl、Karl Rehrl 和 Timo Vornberger 发布。仓库月度数据包由公开轨迹加工而来。原始数据按 CC BY 4.0 使用，仓库代码使用 MIT License。 [数据发布页](https://zenodo.org/records/19231310) · [数据许可](data/experiment_data/raw/sitpet/metadata/LICENSE.md) · [代码许可](LICENSE)
