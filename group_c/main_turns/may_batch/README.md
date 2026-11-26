# 五月主路口东西分开放行实验

每个 90 秒周期先放西进口，再放东进口，随后南北进口同时放行，最后开放四条人行横道。12 个入选小时各运行 10 个种子，每组固定配时、RF、XGBoost 使用同一份发车、转向和行人文件。车辆路线只经过主路口。

## 新旧配时的结果

| 配时 | 原版车均等待（秒） | 新版车均等待（秒） | 新版行程完成率 | 原版碰撞记录 | 新版碰撞记录 |
|---|---:|---:|---:|---:|---:|
| 固定配时 | 497.06 | 609.66 | 64.43% | 0 | 0 |
| RF | 431.02 | 507.73 | 69.42% | 2 | 0 |
| XGBoost | 430.08 | 507.48 | 69.42% | 2 | 0 |

按小时和种子等权，XGBoost 比采用同样分向规则的固定配时每辆少等 102.18 秒（16.76%）。与原版 XGBoost 相比，每辆多等 77.40 秒。车均等待包含路内停驶及排队入网，涵盖全部计划车辆，截止第 3600 秒。行人等待从到达路缘起算至进入斑马线或观察结束。[新版汇总](summary.csv) · [旧版同批运行](previous_permissive/runs.csv) · [旧版原始核验](previous_permissive/provenance.json)

## 按时段和方向比较

| 时段 | 配对数 | 固定车均等待（秒） | RF | XGBoost | 三方案人均等待（秒） |
|---|---:|---:|---:|---:|---:|
| 全部 | 120 | 609.66 | 507.73 | 507.48 | 40.26 |
| 车流高峰 | 40 | 679.67 | 622.83 | 625.16 | 40.27 |
| 车流平峰 | 40 | 454.99 | 270.95 | 267.17 | 40.16 |
| 高人流 | 40 | 694.33 | 629.42 | 630.11 | 40.35 |

在 120 组配对里，RF 等得更短 45 次，XGBoost 更短 25 次，相同 50 次。RF 减 XGBoost 的小时和种子等权均差为 +0.25 秒。按时段类别重抽小时并整列重抽共同种子的 95% 区间为 -5.56 到 +7.16 秒。区间描述这 12 个选定时段。[分时段等待图](figures/period_waits.png) · [逐种子配对图](figures/paired_rf_xgb.png) · [配对与区间](stability.csv)

| 进口 | 固定车均等待（秒） | RF | XGBoost | XGBoost 路内平均队列（辆） | XGBoost 平均等待入网（辆） |
|---|---:|---:|---:|---:|---:|
| 东 | 829.06 | 383.46 | 382.25 | 18.51 | 7.36 |
| 西 | 872.84 | 562.37 | 564.76 | 21.24 | 106.33 |
| 北 | 287.97 | 728.98 | 726.06 | 20.98 | 67.66 |
| 南 | 19.23 | 26.35 | 26.27 | 1.61 | 0.00 |

人均等待在三种方案中逐配对相同。SUMO 和 Blender 的范围均为主信号路口及四条人行横道。此前的轨迹核查在 12 个验证小时识别出 6 段外侧渠化道通行，均未覆盖计入需求的首次进口事件。每个种子使用这一组真实窗口对应的 19,753 辆车和 4,523 次过街请求。[分方向排队](figures/direction_queues.png) · [人车等待](figures/direction_waits.png) · [原始轨迹归属](slip_passages.csv) · [窗口核查](input_audit.csv)

## 配时与核验

固定方案两个轴向预算各 31 秒。预测方案用每轴较大的进口预测值按比例分 62 秒预算，每轴至少 20 秒。东西预算先扣除西切换到东的 3 秒黄灯和 3 秒全红，剩余绿灯按训练期东西进口数分配，东进口取最近整数，西进口获得余数。固定配时的西、东、南北绿灯分别为 19、6、31 秒。三个机动车相位各有 3 秒黄灯及 3 秒全红。行人于周期内第 74–80 秒准入，再清空 9 秒。南北进口维持左转让行。[逐窗口配时](plans.csv) · [路网信号连接](../scene/signal_map.json)

360 次运行共核对 20,736,000 个机动车与行人灯态。东西进口同时处于绿灯或黄灯的秒数、行人准入错位、闯红、行人占用横道时的冲突放行、车身与已占用横道的重叠和仿真碰撞均为零。旧版的四条碰撞来自两个场景，在 RF 与 XGBoost 中各出现一次。新版对这些场景使用相同需求。[逐次结果](runs.csv) · [灯态与轨迹核验](verification.json) · [旧版碰撞](previous_permissive/collision_events.csv) · [旧版逐秒轨迹](previous_permissive/collision_trace.csv)

## 复现

在本目录使用 SUMO 1.28.0 及含 pandas、NumPy、matplotlib 的 Python。将 SUMO_HOME 指向含 bin 的安装目录。以下步骤复用五月输入核查，在新的目录生成结果。[原始运行清单](provenance.json)记录源文件、输入和 SUMO 的校验值。清单中的 `may_batch/run_batch.py` 现位于 [src/run_batch.py](../src/run_batch.py)，文件内容相同。

```powershell
$repo = (Resolve-Path ../../..).Path
$work = Join-Path (Split-Path $repo -Parent) 'may_west_then_east_rerun'
$out = New-Item -ItemType Directory -Path (Join-Path $work 'results') -Force
$cache = Join-Path $work 'cache'
Copy-Item -LiteralPath input_audit.csv,slip_passages.csv -Destination $out
python ../src/run_batch.py pilot $repo $out $cache
python ../src/run_batch.py batch $repo $out $cache --workers 6
python ../src/summarize.py $out
python ../src/collision_trace.py $repo $out --cache $cache
```
