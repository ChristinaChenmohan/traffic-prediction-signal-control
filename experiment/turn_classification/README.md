# 新版车辆类别与 12 类转向盲审

本实验使用正式月包的分层样本和去标签的原始轨迹图，对比分辨出来的进口和转向。默认阅读[已完成的 AI 盲判报告](results/ai_visual/REPORT.md)与[逐条结果](results/ai_visual/comparison.csv)。[证据准备报告](results/REPORT.md)记录抽样及原始数据来源。人工复核模板和评价程序保留供独立人员后续使用。

## 抽样方案

从 `data/model_data/2025-01.zip` 至 `2025-06.zip` 的 `vehicle_turns.csv.gz` 读取已观测到进口、在发布台账中判为机动车的事件。以 **进口 × 直接/修订方法/未知/掉头 × 发布转向** 分层。按进口和方法分配约 200 个名额，并在该组现有转向间均分。稀少子层达到总体数量上限后，剩余名额只在同进口、同方法的其他转向间分配。

- 直接转向给北、西各 30 条，东、南各 18 条。末段东出口推断给北、西各 18 条，短间隔和孤立跳点给北各 18、14 条。
- 未知转向给北、西各 10 条，东、南各 4 条。每个进口保留 2 条掉头。
- 层内按 UTC 入区月份、维也纳本地时段、进入时间和对象 ID 排序。用种子 **42** 选一个随机起点，再做等概率系统抽样。每条记录最多选一次。该层每条的入选概率为 `n_h/N_h`，即该层抽取数除以该层总体数。抽样顺序随机打散后生成盲审 ID。
- 抽样在读取原始轨迹之前冻结。找不到原始分区、核验失败或轨迹证据不足时，原样本和原因仍然保留。原始来源是台账的 `source_day_utc`，它与按首次入区归属的月包日期可以不同。

[抽样清单](results/sample_manifest.csv)、[分层总体和入选概率](results/strata.csv)、[抽样回执](results/sampling.json)含发布标签或抽样层，供实验管理员保存。

## 复核者拿什么

只分发 `blind.zip`。在本地解压后打开 `index.html`，按 `TC...` 编号查看图片和点表。证据来自原始日分区，先比对发布源索引的文件长度和 SHA-256，再提取被抽中的轨迹。点表保留相对时间、位置、方向、速度、尺寸和跟踪状态。图上用颜色和箭头表示先后，标出首个进口围栏命中、出口围栏内观测点、断点和相邻位置跳变。所有围栏按同一方式展示，外围落点如果超出图示范围仍保留在点表内。围栏命中是定位提示，实际出口是否清楚由复核者判断。

盲审材料只含匿名 ID、图表与证据状态。原始 `object_class`、正式进口与转向判定、修订字段和原始对象 ID 都留在盲审包之外。确实需要查看真实对象或明确转向但轨迹不足时，填写 `uncertain`。车辆类别可以独立判读，即使出口无法确认。

[复核表](results/review_template.csv) 每个样本一行。保留样本 ID、批次号和证据状态，填写以下列：

| 字段 | 允许值或说明 |
|---|---|
| `reviewer_id` | 独立复核者编号 |
| `vehicle` | `yes / no / uncertain` |
| `inlet` | `north / east / south / west / uncertain` |
| `turn` | `left / straight / right / u_turn / uncertain` |
| `entry_evidence`、`exit_evidence` | 分开填 `yes / no / uncertain` |
| `confidence` | `high / medium / low` |
| `rationale`、`notes` | 判断依据必填，补充意见可留空 |

每位复核者独立填写一份表。默认需要两份判断。遇到分歧，由第三位复核者在单独表内写明判断依据，再用 `--adjudication` 提交。统计会列出仍待复核或裁定的 ID。只有车辆、进口、转向和进出口证据达到对应条件时才形成相应参照值。空白表可以用于生成待复核状态。

## 运行方法

在仓库根目录运行。需要 pandas、NumPy、Matplotlib 和维也纳时区数据。标准库处理 CSV、ZIP 和抽样随机数；绘图使用 Matplotlib。

```powershell
python -B -m experiment.turn_classification.sample --source-ref 583b9a21d716a31dc55fca20c7bc5092c08b38b2
python -B -m experiment.turn_classification.prepare_review --work runs/turn-classification --raw-dir ../research/sitpet_full_public/raw --raw-dir ../research/sitpet_three_months/raw --raw-dir ../data/raw/sitpet/tracks --raw-dir ../research/sitpet_week_validation/raw
python -B -m experiment.turn_classification.evaluate
python -B -m unittest discover -s experiment/turn_classification/tests -v
```

准备盲审时使用新输出目录。若重建同一批样本，可用 `--cache` 指向之前校验过的 `runs/…/cache`。不提供本地原始目录时程序保留抽样和模板，证据状态为缺失。图、点表、ZIP 和缓存放在 Git 忽略的 `runs/`。

收到两份独立人工复核后，可在本地运行：

```powershell
python -B -m experiment.turn_classification.evaluate --review runs/turn-classification/reviewer-a.csv --review runs/turn-classification/reviewer-b.csv --output runs/turn-classification/review_results.json
```

脚本会核对抽样清单哈希、证据清单、盲审批次与样本 ID，再分别统计车辆类别、进口及转向。转向输出包括左/直/右混淆矩阵、分进口、直接分类与各修订方法、典型分歧及判断依据。掉头保留在有标签的分项比对中。人工能判断、算法标为未知的案例单列。无法独立判断的记录保留在分母说明和证据不足统计中。只有单人可用时，可指定 `--min-reviewers 1`，结果会标出单人复核。

报告只解释抽样的一致率。刻意多抽北、西和修订样本后的简单比例描述这 200 条样本。仓库的 **91.03%** 是发布标签覆盖率。若今后需要推估全量结果，须按各层总体和入选概率设计加权，另行说明证据不足引起的偏差和不确定性。

