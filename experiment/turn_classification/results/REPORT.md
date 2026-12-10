# 新版转向盲审的抽样和证据准备

2026 年 12 月 9 日。状态 **`pending_manual_review`**。已冻结 **200 条**真实原始轨迹的盲审样本并为每个样本生成图和点表，已收回的独立人工判断为 **0**。车辆类别一致率、转向一致率和混淆矩阵留待真实复核结果。[机器可读结果](summary.json)

## 1. 正式数据和规则

本次读取 [GitHub 正式数据口径](https://github.com/ChristinaChenmohan/traffic-prediction-signal-control/tree/583b9a21d716a31dc55fca20c7bc5092c08b38b2/data) 对应的六个本地月包。使用 2025 年 1–6 月原始轨迹的项目来源索引和路口围栏。每个月包的 SHA-256 见 [抽样回执](sampling.json)。

| 环节 | 发布实现 |
| --- | --- |
| 车辆类别 | `traffic_day.py` 按对象 ID 读取轨迹。稳定状态 `TRACKING` 的点中，`vehicle` 标签严格过半才进入机动车口径。直接转向还检查从入口到确认出口这段的车辆点比例。 |
| 进口及转向 | 取最早落在四个进口围栏之一的稳定观测点，确认进口。转向结合中央区经过证据、方向以及同一出口的两个连续点，按进口和出口映射为左、直、右或掉头。异常断点、坐标跳变、绕行嫌疑、中央区或出口证据不足等会阻止直接确认。 |
| 末段推断东出口 | 北或西进口的断尾轨迹满足方向、位移和中央区等条件时，将末段方向投射到东出口围栏，距离不超过 3 米才恢复标签。已有记录的 `first_out_ms` 与 `outlet_confirmed_at_ms` 保持为空。 |
| 短间隔修订 | 北进口轨迹出现超过 1 秒、至多 1.5 秒的短间隔时，核对前后运动，继续寻找已观测的稳定出口。 |
| 孤立跳点修订 | 对北进口的孤立异常点，核对跳点前后在至多 400 毫秒内能否合理衔接，并要求后续稳定出口证据。 |
| 发布与汇总 | 修订应用脚本仅替换经批准的未知标签，保留对象 ID、进口和首次入区时刻。随后按首次入区的 15 分钟窗重计。未知和掉头不进入 12 类左/直/右车流。 |

[车辆和转向实现](https://github.com/ChristinaChenmohan/traffic-prediction-signal-control/blob/583b9a2/data/preprocessing/scripts/traffic_day.py) · [修订判定](https://github.com/ChristinaChenmohan/traffic-prediction-signal-control/blob/583b9a2/data/preprocessing/scripts/review_turn_repairs.py) · [修订应用](https://github.com/ChristinaChenmohan/traffic-prediction-signal-control/blob/583b9a2/data/preprocessing/scripts/apply_turn_repairs.py) · [数据报告](https://github.com/ChristinaChenmohan/traffic-prediction-signal-control/blob/583b9a2/data/REPORT.md) · [EDA 报告](https://github.com/ChristinaChenmohan/traffic-prediction-signal-control/blob/583b9a2/data/eda/EDA_REPORT.md)

六个月台账有 **4,203,494** 个观测进口事件，其中 **3,826,503** 个取得左/直/右标签，覆盖率 **91.03%**。另有 **376,439** 个未知和 **552** 个掉头。**91.03% 是被赋予转向标签的比例**。类别或转向对不对，需要下面的独立样本复核。

## 2. 已冻结的抽样

按进口、记录类型和算法转向划成 **27 个非空层**。层内按 UTC 入区月份、维也纳本地时段、入区时刻排序，用固定种子 42 做等概率系统抽样，随后将盲审编号随机打散。各层总体和实际入选概率已保存。脚本在抽样时保留原始未知样本、不使用是否存在本地轨迹决定入选。[私有抽样清单](sample_manifest.csv) · [每层总体及入选概率](strata.csv)

| 发布进口 | 左转 | 直行 | 右转 | 未知 | 掉头 | 共 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 北 | 44 | 25 | 11 | 10 | 2 | 92 |
| 东 | 6 | 6 | 6 | 4 | 2 | 24 |
| 南 | 6 | 6 | 6 | 4 | 2 | 24 |
| 西 | 10 | 28 | 10 | 10 | 2 | 60 |
| **合计** | **66** | **65** | **33** | **28** | **8** | **200** |

| 记录类型 | 样本数 |
| --- | ---: |
| 直接确认的左/直/右 | 96 |
| 修订 · 末段推断东出口 | 36 |
| 修订 · 短间隔 | 18 |
| 修订 · 孤立跳点 | 14 |
| 未知 | 28 |
| 掉头 | 8 |

2025 年 1–6 月样本数依次为 **32、29、34、30、36、39**。本地时间 00–05、06–09、10–15、16–19、20–23 时段分别有 **17、35、78、54、16** 条。北、西合计 **152 条**。北进口右转总体共 154 条，这次抽中 11 个不同 ID，来自 153 条直接确认中的 10 条，以及唯一一条短间隔修订。清单的种子和层内概率可追溯，用于解释抽样与总体分布的差异。

## 3. 证据与独立人工复核状态

**TC001–TC200 全部有盲审材料。** 从 **119 份**通过大小和 SHA-256 核验的原始日分区共提取了 **81,084 个**逐点观测。每条样本的稳定跟踪点数与月包记录吻合。缺失分区、缺失对象和核验失败均为 **0**。每个样本有路线与时序图、点表和待填写表。盲审包排除了算法标签、修订信息和原始分类器的 `object_class`。 [逐样本证据状态](evidence_manifest.csv) · [空白复核表](review_template.csv)

**人工评价尚未执行。** 同一批样本的 AI 图像盲判已完成，结果见[独立的 AI 盲判报告](ai_visual/REPORT.md)。样本包含全部 28 条算法未知记录，其中发布原因有 25 条未找到连续出口、2 条缺少主要中央区证据、1 条通过路口时车辆类别不确定。36 条末段推断样本在发布台账中都缺少实际出口确认时间。原始点可供复核，出口是否足够清楚由独立复核者判断。这里列的是现有代码的原因记录和证据边界，错误数量需靠复核确定。

样本只从发布车辆台账选取。人工可以发现这批已判车辆中的非车或不可判对象。要量化漏掉的车辆或识别非车辆的能力，还需要独立抽取被排除的轨迹或取得视频参照。北、西和修订样本刻意加抽。收到真实复核后，简单比例仅描述被复核且可判的样本。若估计总体，需要考虑抽样概率、不可判样本和同一公开轨迹带来的证据限制。

## 4. 实际运行和验证

使用 Python 3.12 环境。从仓库根目录执行抽样、原始证据提取及空白表评估。最终审核包通过 ZIP 校验，200 个图和 200 个点表逐一对应编号，公开的盲审点表字段未带算法标签。检查了直接确认、未知和修订案例的绘图显示。7 项自动化测试全部通过，包含种子复现、极少类别抽样、跨 gzip 块抽取、隐藏来源类别、盲审批次与重复标签校验、未知和缺证据统计、复核分歧处理。

另外将抽样命令加上 `--output runs/turn-classification-dec09-final/repro` 重跑。两次生成的 `sample_manifest.csv` SHA-256 完全相同。

```powershell
python -B -m experiment.turn_classification.sample --source-ref 583b9a21d716a31dc55fca20c7bc5092c08b38b2
python -B -m experiment.turn_classification.prepare_review --work runs/turn-classification-dec09 --workers 8 --raw-dir ../research/sitpet_full_public/raw --raw-dir ../research/sitpet_three_months/raw --raw-dir ../data/raw/sitpet/tracks --raw-dir ../research/sitpet_week_validation/raw
python -B -m experiment.turn_classification.prepare_review --work runs/turn-classification-dec09-final --cache runs/turn-classification-dec09/cache --workers 8 --raw-dir ../research/sitpet_full_public/raw --raw-dir ../research/sitpet_three_months/raw --raw-dir ../data/raw/sitpet/tracks --raw-dir ../research/sitpet_week_validation/raw
python -B -m experiment.turn_classification.evaluate --review experiment/turn_classification/results/review_template.csv
python -B -m unittest discover -s experiment/turn_classification/tests -v
```

本地盲审包是 `runs/turn-classification-dec09-final/blind.zip`。给复核者只提供该包，样本标签由实验管理员保留。使用程序统计收到的独立判断前，保持 [summary.json](summary.json) 的 `metrics: null`。没有采信旧 A3 审查、程序输出或 AI 判读作为人工参照。

