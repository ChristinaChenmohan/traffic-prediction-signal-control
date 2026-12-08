# 短时车流预测与自适应信号配时

项目用奥地利萨尔茨堡一个信号路口的 SIT-PET 轨迹数据，研究两个问题。接下来 15 分钟，四个进口各会来多少左转、直行和右转车辆？拿到预测和当前队列后，怎样分配绿灯，才能减少等待和期末排队？

```mermaid
flowchart LR
    A["A 组：轨迹清洗与 12 类转向统计"] --> B["B 组：XGBoost 预测下一窗车流"]
    B --> C["B 组：SVR 评估并分配绿灯时长"]
    Q["四进口当前队列"] --> C
    C --> D["SUMO 在实测入口需求下回放"]
    A --> D
    D --> Q
    D --> E["C 组：6 月独立验证与 Blender 展示"]
```

## 数据与两阶段结果

- **数据处理。** 重建 2025 年 1–6 月四进口、十二转向的 15 分钟计数，保留逐车转向、窗口质量、行人和日历信息。北进口分类覆盖率经修订由 **77.46% 提高到 82.70%**。北侧渠化道在主路口入口前分流，右转统计采用主路口观测范围。 [数据报告](data/REPORT.md)
- **车流预测。** 用过去四窗的 48 个流量特征和 11 个日历特征预测下一窗的 12 个车流量。1–4 月训练，5 月比较五个模型和上一窗延续基线，选出 **XGBoost**。6 月独立测试 MAE 为 **4.03 辆/转向/15 分钟**，比延续基线低 **15.18%**。 [预测报告和结果](group_b/forecast/REPORT.md)
- **信号配时。** 每 15 分钟根据预测车流和四进口当前队列，给四个车辆阶段按秒分配绿灯，连续执行五个 **180 秒**周期。2–4 月生成 **54,360** 条 SUMO 训练结果，5 月在 **422 小时、1,266 个窗口**对比 MLP、KNN、SVR、随机森林、XGBoost。**SVR** 综合第一，全路口平均等待 **60.91 秒/辆**，期末平均排队 **22.47 辆**，北口左转期末平均 **6.06 辆**。 [放行规则、配时报告和结果](group_b/timing/REPORT.md)
- **C 组交接。** 两份已训练模型可以直接接入。6 月车流预测测试已经完成，6 月配时独立验证和 Blender 展示由 C 组完成。校准 SUMO 时应复现 B 组发现的步道连接处行人互堵。 [C 组接入说明](group_c/README.md)

## 运行

在仓库根目录使用 Python 3.10。依赖包含 SUMO 1.28.0 和 libsumo。

```text
python -m pip install -r requirements.txt
python group_b/forecast/run.py
python group_b/timing/run.py
```

第一条运行脚本依次完成预测的准备、训练、5 月验证和 6 月测试，默认输出到 `runs/forecast/`。第二条读取这次预测产物，默认跑新版全量配时，输出到 `runs/timing/`。完整配时跑过约 **55 分钟**，也可加 `--sample` 先小批运行。复跑时的临时文件留在 `runs/`，随仓库交付的结果在两个模块各自的 `results/`。

## 仓库导航

- [data/](data/README.md) · 1–6 月成品数据、数据处理代码、独立实验参考数据。
- [group_b/forecast/](group_b/forecast/README.md) · 车流模型、运行入口、XGBoost 和结果。
- [group_b/timing/](group_b/timing/README.md) · 配时模型、SUMO 路网与放行规则、SVR 和结果。
- [group_c/](group_c/README.md) · 6 月验证和演示交接。
- [experiment/](experiment/README.md) · 独立车辆计数实验。运行 `python -m experiment.verify_reports` 核验发布报告。 [实验数据和环境](data/experiment_data/README.md)

## 数据来源与许可

SIT-PET 由 Markus Steinmaßl、Karl Rehrl 和 Timo Vornberger 发布。月度数据包来自公开轨迹，包含本项目的转向修订、汇总和质量标记。原始数据按 CC BY 4.0 使用，仓库代码见 MIT License。 [数据发布页](https://zenodo.org/records/19231310) · [数据许可](data/experiment_data/raw/sitpet/metadata/LICENSE.md) · [代码许可](LICENSE)
