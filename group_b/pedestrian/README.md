# 五月行人过街实验与 Blender 回放

## C 组直接打开

用 Blender 5.2.1 打开 [XGBoost 回放](pilot/xgb/xgb_replay.blend) 或 [固定配时回放](pilot/fixed/fixed_replay.blend)。两份文件都已烘焙，包含完整一小时的动画、路面、斑马线、八个信号灯和俯视相机。路口中心为原点，北向上，每 Blender 单位 1 米。蓝色长方体代表车辆，橙色代表行人，圆灯控制车辆，方灯控制所在路口臂的斑马线。播放范围为第 1 至 86400 帧，每秒 24 帧。仿真第 t 秒对应第 1 + 24t 帧。灯色瞬时切换，连续位置在相邻观测间线性插值。

建议先打开 XGBoost 回放，定位对象 `p.south.0.2`。它在第 1153 帧（48 秒）到达南侧路缘等待区，第 2161 帧（90 秒）踏上斑马线，第 2257 帧（94 秒）离开斑马线，累计等待 42 秒。两份 .blend 都已在后台重新打开，各抽查 19 个时刻的全部活跃对象、坐标、可见性及八个灯色，并与 SUMO 原始输出比较。

需要替换成美术模型时，在同一个方案目录内使用 `trajectories.xml.gz`（vehicle/person）、`tls.xml`（实际灯态）和 `crossing_events.csv`（逐人事件）。[路网](scene/junction.net.xml) 和 [灯头映射](scene/signal_map.json) 为两个方案共用。信号索引 0–3 为北、东、南、西进口车辆，4–7 为北、东、南、西侧斑马线。使用所在臂命名，北侧斑马线横跨北臂，行人沿东西方向走。逐车坐标在 SUMO 轨迹中代表前保险杠中心；本回放按 5 米车长将车身中心后移了 2.5 米。

## 场景与需求

五月验证集的四进口车流预测沿用 B 组主模型。SUMO 1.28.0 模拟直行车和单次过街的行人。东西车流与北、南侧行人兼容，南北车流与东、西侧行人兼容。周期 90 秒，机动车可分配绿灯 80 秒，两次切换各用 3 秒黄灯及 2 秒全红。四条人行横道长 6.4 米，设定步速 1.3 米/秒。行人准入期至少 7 秒，在兼容车流绿灯结束前 9 秒关闭行人准入，让已进入斑马线的行人继续通过。9 秒为向上取整的标称过街时间加 4 秒余量。机动车每相位原有 20 秒下限已能容纳准入和清空，首轮机动车绿灯与原实验一致。这些数值属于简化路口的仿真设定。

A 组每条斑马线每 15 分钟记录进入次数。每次进入对应一个模拟过街请求，起步侧等概率，计划出发时间在对应窗口均匀抽样，起点为靠近路缘的短接近段。实测进入次数用于生成需求，等待时间由仿真估计。行人的随机流独立于机动车。每个时段和种子使用同一批车和人，三个控制方案共用需求文件，文件哈希在 runs.csv 中。控制器只使用车辆预测；行人准入规则对各方案相同。

车均等待为全部计划车辆的路内停止时间与入网延迟之和除以计划车辆数。首轮另从逐秒轨迹独立重算。行人以首次进入起步侧路缘等待区（walkingarea）为到达路边时刻，用首次进入 crossing 的秒数减去该时刻，包含等待区内到入口的短距离步行。分母为全部计划请求；截至 3600 秒仍等待的行人按截至该秒累计，尚未到达等待区者累计 0 秒。approaching、waiting、crossing、cleared 单列。各方向队列使用新网中真实的机动车道，以速度不超过 0.1 米/秒计数。

## 实验与结果

- [首轮](pilot/runs.csv)使用 2025-05-01 07:45–08:45 UTC 和种子 42。973 辆车的需求文件与原始 B3 回放哈希相同。217 次过街请求分别来自北 48、东 72、南 55、西 42。固定与 XGBoost 的车均等待分别为 16.55 秒和 15.16 秒，行人均值分别为 21.88 秒和 22.22 秒。到截止时两方案分别有 2 人和 1 人仍在等待。[独立核对](pilot/independent_check.json)
- [选时记录](batch/selection.json)保留原有四个机动车高峰和四个平峰小时。五月分为 2–8、9–15、16–22、23–31 日四段，各在未使用的日期中选行人进入总数最高的完整整点小时，要求四个窗口都有车辆验证数据和完整行人数据，同分取最早 UTC。5 月 1 日单列为展示。新增时段为 5 日 15:00、12 日 15:00、21 日 14:00、26 日 15:00 UTC，过街数依次为 483、520、535、485。
- [三方案汇总](batch/summary.csv)按时段和种子等权；种子为 42–51。360 次运行中，每次完整验证 3600 个实际灯态及轨迹时间步，逐秒样本中行人红灯进入和与冲突车流放行同时占用斑马线的计数均为 0。P95 列为各运行内第 95 百分位数的平均值。时段是有意挑选的案例，多个种子只改变到达过程。
- [配对差值](batch/paired_differences.csv)中的差值为该模型减去参照方案，负数表示等待缩短。[对比图](batch/wait_differences.png)中点为十个种子的平均差值，线段为最小至最大差值。[方向表](batch/direction_summary.csv)分别列出各侧行人平均等待与进口车辆平均排队。
- [批量逐次结果](batch/runs.csv)、[分方向明细](batch/directions.csv)和[逐窗口配时](batch/plans.csv)用于审阅。批量实验保留核对后的指标与哈希，完整逐秒轨迹保存在首轮两套方案中。

## 本地复现

从本目录执行。SUMO 使用上级 requirements-sumo.txt 的环境，绘图使用含 matplotlib 的模型环境。行人需求来自 A 组派生表，读取至五月最后一个窗口。下列命令将单小时和批量结果分别写入 `pilot_rerun` 和 `batch_rerun`。

```powershell
python run_pedestrians.py pilot --output pilot_rerun
python check_pilot.py pilot_rerun
python run_pedestrians.py batch --output batch_rerun --cache "$env:TEMP/group_b_ped_cache" --workers 6
python summarize.py batch_rerun --plot

blender -b --factory-startup --python-exit-code 1 -P blender_replay.py -- pilot_rerun/xgb
blender -b pilot_rerun/xgb/xgb_replay.blend --python-exit-code 1 -P ../../group_c/blender/verify_replay.py -- pilot_rerun/xgb --original-scene
```

ped_scene.py 可从 B3 源路网重新生成含行人的 scene；ped_inputs.py 负责按窗口匹配和选时，ped_run.py 负责配对需求与信号，ped_measure.py 从实际轨迹和行程表提取等待、队列与核查结果。fixed 文件的烘焙与验证命令使用相同格式，将 xgb 替换为 fixed 即可。
