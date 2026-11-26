# C 组 · 主路口仿真与 Blender 回放

五月的最终场景包括四个进口的左、直、右转和四条人行横道。西、东进口依次放行，南北进口左转让行。范围为主信号路口，外侧渠化道的实测归属保留在审计记录中。[路网、转向与配时](main_turns/README.md) · [渠化道逐段记录](main_turns/training/slip_passages.csv.gz)

## 打开 5 月 1 日的回放

三套文件使用同一小时、同一批车辆、相同转向和行人。使用 Blender 5.2.1 打开，时间为 07:45–08:45 UTC，第 1 帧对应 0 秒，每秒 24 帧。

| 方案 | Blender 文件 | 逐秒轨迹 | 实际灯态 |
|---|---|---|---|
| XGBoost | [打开回放](main_turns/pilot/xgb/xgb_turns.blend) | [轨迹](main_turns/pilot/xgb/trajectories.xml.gz) | [灯态](main_turns/pilot/xgb/tls.xml) |
| RF | [打开回放](main_turns/pilot/rf/rf_turns.blend) | [轨迹](main_turns/pilot/rf/trajectories.xml.gz) | [灯态](main_turns/pilot/rf/tls.xml) |
| 固定配时 | [打开回放](main_turns/pilot/fixed/fixed_turns.blend) | [轨迹](main_turns/pilot/fixed/trajectories.xml.gz) | [灯态](main_turns/pilot/fixed/tls.xml) |

三套回放共用主路口模板，每套使用自己的 SUMO 轨迹和灯态。原始核验回执中的 `fixed_replay_nw.blend` 和 `xgb_replay_nw.blend` 对应下方的两份直行模板，车辆、行人和信号动画按各自指纹核对。[校验记录](main_turns/pilot/main_junction_check.json) · [XGBoost 预览](main_turns/pilot/xgb/preview.png)

## 等待时间与排队

12 个五月时段 × 10 个种子 × 3 种配时。每个配对共用车辆、转向、过街请求。车均等待为固定配时 609.66 秒、RF 507.73 秒、XGBoost 507.48 秒，三方案人均等待均为 40.26 秒。新版 360 次运行的碰撞记录为零。[结果、局限与复现命令](main_turns/may_batch/README.md)

## 开发资料

| 位置 | 用途 |
|---|---|
| [训练期转向份额](main_turns/training/turn_shares.csv) · [分层选择](main_turns/training/routing_policy.json) | 1–4 月 120 天校准；主口右转、支路、配不到出口分别记录 |
| [仿真入口](main_turns/src/pilot.py) · [批量入口](main_turns/src/run_batch.py) · [回放生成与核对](main_turns/src/blender_turns.py) | 从既定需求生成各方案、核验 SUMO 并烘焙相应动画 |
| [直行 XGBoost 模板](blender/templates/xgb_straight.blend) · [固定配时模板](blender/templates/fixed_straight.blend) | 供重建场景时使用的早期直行模板，含 973 个车辆和 217 个行人 ID |
| [两日转向试算](turn_assessment/assess_turns.py) · [北进西出两条主口实测轨迹](turn_assessment/north_to_west_examples.png) | 4 月 8 日和 12 日的可行性检查；完整校准数据见训练期转向份额 |

在仓库根目录运行 `python group_c/turn_assessment/assess_turns.py . RAW OUT` 可重建两日转向表和实测轨迹图。`RAW` 是包含 2025 年 4 月 8 日和 12 日原始轨迹文件的目录，`OUT` 为结果目录。

在仓库根目录重建直行模板时，用 Blender 打开对应的 B 组回放。下例生成 XGBoost 模板并核对 19 个时刻的车辆位置、朝向和灯色。固定配时使用相同命令，将 `xgb` 换为 `fixed`。最终含转向的三套动画按[主口回放步骤](main_turns/README.md#复现)生成。

```powershell
blender -b group_b/pedestrian/pilot/xgb/xgb_replay.blend --python-exit-code 1 -P group_c/blender/main_junction.py -- xgb_straight.blend
blender -b xgb_straight.blend --python-exit-code 1 -P group_c/blender/verify_replay.py -- group_b/pedestrian/pilot/xgb
```

SIT-PET 由 Markus Steinmaßl、Karl Rehrl、Timo Vornberger 发布。实测路径图使用其路口底图与轨迹资料。[数据来源](../data/raw/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
