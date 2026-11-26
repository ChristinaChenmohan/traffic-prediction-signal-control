# B 组 · 车流预测和信号配时

预测任务使用 SIT-PET 四进口历史一小时的车辆计数和奥地利当地日历，预测未来 15 分钟的进口观测车辆数。方向顺序为东、西、南、北。2025 年 1–4 月用于训练，5 月用于验证与选参，6 月用于定版后的预测评估。训练与最终评分各有独立入口。

## 查阅冻结结果

- `models/b12_train_validation_v1/` 保存六个模型包。主模型为 XGBoost，RF 为对照。每个 joblib 包含 estimator、输入版本、特征顺序、输出顺序、调用方法和预测下限。基线调用 transform，其余模型调用 predict。对建模输入按模型的 columns 排序，使用包中指定的 standardized 或 unscaled 版本，预测结果裁剪到零及以上。
- `results/forecast_may/` 保存逐时刻预测、汇总指标、调参记录、配对比较和图。manifest.json 记录训练数据哈希、标签时间口径相关的高峰定义、软件版本和入选参数。整体 MAE 为 XGBoost 8.07、RF 8.18 辆/进口/15 分钟。5 月同时用于选参。
- 6 月共有 1,840 个有效时刻。六个冻结模型中，XGBoost 整体 MAE 最低，为 8.66，RF 为 8.77，上一时段基线为 10.95 辆/进口/15 分钟。两种高峰口径下，XGBoost 和 RF 各领先一次。[六月最终评估、预测表与结果图](results/forecast_june/README.md)
- [行人特征对照](results/pedestrian_asof_ablation/metrics.csv)比较了同一 XGBoost 加入 16 列滞后行人计数的变化。3 月和 4 月整体 MAE 分别增加 0.048 和 0.007 辆，4 月高流量子集略有改善。主模型采用车辆历史和日历。配时仿真中使用的真实过街需求见[行人实验](pedestrian/README.md)。
- [渠化道轨迹归属](results/nw_slip_lane_audit/README.md)记录支路车辆与主路口进出口计数的关系。[C 组最终场景](../group_c/README.md)含主口转向和行人。
- `scene/` 保存三个路网源文件和编译后的 junction.net.xml。四条进口各一条直行车道，长约 250 米，限速 13.89 m/s。
- `results/sumo_replay_may01/` 保存 07:45–08:45 UTC 的完整回放。C 组可选 fixed、rf 或 xgb，用同目录的 trajectories.xml.gz 和 tls.xml 同步车辆和灯态。run.sumocfg 按相对路径引用共用路网和需求，请保留目录结构。scene 源文件和路网应与回放一起交接。
- `results/sumo_batch_may/` 保存 8 个连续小时、每小时 10 个种子的比较。selection.json 解释选时，runs.csv、queues.csv 是汇总计算的输入；逐秒轨迹仅保留在首轮回放中。

## 环境与复现

以下命令在 Windows PowerShell 的 group_b 目录执行。使用 Python 3.14，模型环境匹配原训练包版本，SUMO 环境使用 1.28.0。环境可安装在仓库之外。中文图表使用 Microsoft YaHei 字体。A 组数据应位于仓库根目录下的 data/training/sitpet_asof_v1。

```powershell
py -3.14 -m venv .venv-models
py -3.14 -m venv .venv-sumo
.\.venv-models\Scripts\python.exe -m pip install -r requirements-models.txt
.\.venv-sumo\Scripts\python.exe -m pip install -r requirements-sumo.txt

# 将本轮模型、预测和比较图写入各自的复现目录。
.\.venv-models\Scripts\python.exe forecasting\train_validate.py --output reruns\training
.\.venv-models\Scripts\python.exe forecasting\analyze_validation.py --source reruns\training\results\forecast_may --output reruns\training\results\forecast_may
.\.venv-models\Scripts\python.exe forecasting\pedestrian_ablation.py ..\data\training\sitpet_asof_v1 --output reruns\pedestrian_ablation

# 按冻结协议复核六月分数，结果写入新的复现目录。
.\.venv-models\Scripts\python.exe forecasting\evaluate_june.py --output reruns\forecast_june

# SUMO 默认读取冻结的五月预测表与 scene/junction.net.xml。
.\.venv-sumo\Scripts\python.exe simulation\run_replay.py --output reruns\may01
.\.venv-sumo\Scripts\python.exe simulation\run_batch.py --output reruns\batch --cache cache\paired
.\.venv-models\Scripts\python.exe simulation\analyze_batch.py --results reruns\batch
```

SUMO 可以使用安装了 requirements-sumo.txt 的虚拟环境，也可通过 SUMO_HOME 指向包含 bin 和 data 的 Windows 安装目录。run_batch 的检查点按每个时段和种子分别写入，重试可复用相同协议的已完成任务。绘图会更新指定输出目录内的派生图表。

## B3 直行版本的控制与指标

需求采用各进口观测计数，在相应 15 分钟窗口内按种子均匀采样计划出发秒数。同一时段、同一种子的三种方案共享相同的车辆需求。绿灯分配只读取预测，验证目标用于生成仿真需求。每 15 分钟更新一次，区间内执行 10 个 90 秒周期；东西与南北各取对向较高预测量，按比例分配 80 秒绿灯，限制为每组 20–60 秒。其余时间用于每次切换的 3 秒黄灯和 2 秒全红。固定方案为 40/40。

等待指标按全部计划车辆计算至仿真截止的路内停止等待与入网延迟之和。队列为各进口速度不超过 0.1 m/s 的车辆数。每次运行核对 3,600 个实际灯态、相位和时刻，并单列未完成/未进入车辆。原始轨迹日志适合回放和进一步核查。

本项目测量简化路口的离线预测回放。8 个入选小时中，高峰全为工作日，平峰全为周末；同一小时的多个种子只改变逐车到达过程。80 组配对中 RF 胜 32、XGBoost 胜 37、持平 11，控制排名随时段和种子变化。
