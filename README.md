# 短时车流预测与信号配时

奥地利萨尔茨堡的 SIT-PET 数据记录了同一信号路口的车辆轨迹、行人和灯态。本项目用过去一小时的车辆观测预测未来 15 分钟东、西、南、北四个进口的车数，再把预测量换算成 SUMO 绿灯时长，用同一批车辆和行人比较三种配时。在 Blender 中可以同步查看逐秒轨迹和实际灯色。[原始数据与许可](data/raw/README.md)

| 工作 | 当前成果 | 查看或复现 |
|---|---|---|
| A 组 · 数据 | 车辆历史与当地日历编码为 27 列，提供训练、验证、测试及独立行人／天气扩展 | [分工与运行入口](group_a/README.md) · [共享数据](data/training/sitpet_asof_v1/README.md) |
| B 组 · 预测与配时 | 一个基线、五个模型。五月选定 XGBoost，六月完成最终预测评估，RF 为对照 | [六月结果与比较图](group_b/results/forecast_june/README.md) · [训练与复现](group_b/README.md) |
| C 组 · SUMO 与 Blender | 四个进口含左、直、右转，四条人行横道。五月完成三套回放和 120 组配对实验，共 360 次运行 | [三套回放](group_c/README.md) · [等待、排队与灯态](group_c/main_turns/may_batch/README.md) |

## 预测结果

2025 年 1–4 月用于训练（7,031 个时刻），5 月用于验证和选参（1,851 个），6 月用于定版后的时间留出评估（1,840 个）。每个时刻预测四个进口，MAE 单位为辆／进口／15 分钟。

| 六月 MAE | 上一时段基线 | RF | XGBoost |
|---|---:|---:|---:|
| 全部有效时刻 | 10.95 | 8.77 | **8.66** |
| 实际高流量 | 11.73 | 9.64 | **9.59** |
| 训练期预定的繁忙时段 | 11.60 | **9.10** | 9.13 |

XGBoost 全月 MAE 相对基线降低 20.9%，30 天中有 23 天比 RF 更准。两个高峰子集的配对区间均跨过零。分数适用于档案覆盖合格的时段，早期来源诊断曾覆盖 6 月 1 日和半年探索性统计。[六模型评分表](group_b/results/forecast_june/metrics.csv) · [数据覆盖口径](group_a/docs/data_preparation.md)

## 配时与回放

当前路网模拟主信号路口。每 15 分钟更新配时，周期为 90 秒，西、东进口分开放行，南北进口左转让行，行人有独立过街和清空阶段。主路口右转与外侧渠化道已有逐车区分，回放只显示主路口的道路和车辆。[路网与转向比例](group_c/main_turns/README.md)

五月选取 12 个小时，每小时 10 个种子。每一组固定配时、RF 和 XGBoost 都使用相同的车辆、转向及行人需求。车均等待分别为 **609.66、507.73、507.48 秒**，人均等待均为 **40.26 秒**。观察截止于每小时末，车均等待含入网排队。预测方案降低了这些选定场景下的平均车等，RF 与 XGBoost 的等待差距随时段变化。[仿真比较与限制](group_c/main_turns/may_batch/README.md)

用 Blender 5.2.1 打开 5 月 1 日的 [XGBoost 回放](group_c/main_turns/pilot/xgb/xgb_turns.blend)。每秒对应 24 帧，第 1 帧对应仿真起点。[固定配时与 RF 回放](group_c/README.md)

## 复现入口

从仓库根目录运行。A 组的数据环境、B 组的模型环境和 SUMO 1.28.0 分别按组内依赖安装。主路口仿真使用 B 组模型环境中的 pandas、NumPy，并通过 `SUMO_HOME` 定位 SUMO 安装目录。Blender 回放使用 5.2.1。[A 组环境](group_a/README.md) · [B 组环境](group_b/README.md)

| 复现内容 | 命令或步骤 |
|---|---|
| A 组数据交接、来源表和规则证据 | `python -m traffic_preprocessing.asof --stage verify`，然后运行 `python group_a/scripts/package_sitpet.py --verify --extensions` 和 `python experiment/verify_reports.py` |
| 六模型训练和五月选参 | `python group_b/forecasting/train_validate.py --output group_b/reruns/training` |
| 从定版模型复核六月预测 | `python group_b/forecasting/evaluate_june.py --output group_b/reruns/forecast_june` |
| 三方案同需求回放 | `python group_c/main_turns/src/run_batch.py pilot . group_c/reruns/pilot group_c/cache/pilot` |
| 12 个小时、10 个种子的完整仿真 | [批量命令和输入](group_c/main_turns/may_batch/README.md#复现) |
| 重建转向比例、路网和 Blender 动画 | [训练期校准与场景步骤](group_c/main_turns/README.md#复现) |

## 目录

| 路径 | 内容 |
|---|---|
| [group_a](group_a/README.md) | 数据交接、EDA、Notebook、来源脚本、配置和测试 |
| [traffic_preprocessing](traffic_preprocessing/README.md) | A 组公开的预处理 Python 包 |
| [experiment](experiment/README.md) | A 组冻结的计数规则、验证代码与逐文件签名的证据 |
| [data](data/README.md) | A、B、C 共用的输入、字段、原始来源及数据许可 |
| [group_b](group_b/README.md) | 预测模型、五月和六月评分、直行及行人配时实验 |
| [group_c](group_c/README.md) | 主路口转向、信号冲突处理、批量仿真和 Blender 回放 |

项目代码许可见 [LICENSE](LICENSE)。SIT-PET v1.1 由 Markus Steinmaßl、Karl Rehrl、Timo Vornberger 发布，按 CC BY 4.0 使用。天气扩展来自 GeoSphere Austria Freisaal 145 号站。[数据发布页](https://zenodo.org/records/19231310) · [来源与归属](data/raw/README.md)
