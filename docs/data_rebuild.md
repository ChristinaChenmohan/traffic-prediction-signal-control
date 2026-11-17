# SIT-PET 半年 A3 数据重建

主数据覆盖 2025 年 1 月 1 日至 6 月 30 日（UTC），按仓库的[冻结协议](../experiment/configs/data_timing_solution.json)执行。车辆使用连续三个稳定机动车观测确认，点间间隔超过 500 毫秒重置。按首次入区时间归桶，按预测时刻筛选已可用事件。公开轨迹回放采用确认时间加 200 毫秒的模拟延迟，真实接收和处理时间需实测。

共用训练包已提交至`data/training/sitpet_asof_v1/`。只做建模与预处理交接无需再次下载/重建半年原始轨迹；可运行`python -m traffic_preprocessing.asof --stage verify`。严格接口、起点时刻覆盖代理与已执行Notebook见[数据复用与验收补充](data_preparation.md)。本页`query_history`沿用事后档案覆盖筛选；新增`query_history_asof`只使用起点已模拟接收的观测，不能将两种覆盖口径混同。

[70 条轨迹抽查](../experiment/reports/category_audit/REPORT.md)发现短暂机动车标签可能触发确认，且样本集中在少数时段。逐月、逐进口的档案参考差异随数据发布，作为质量线索。标签保持四进口未来 15 分钟的档案参考车流。

## 本地重建

从仓库根目录执行。将两个原始目录改为本地存放 181 个 `tracks_*.csv.gz` 分区的位置，可重复传入 `--raw-dir`。使用已有的[预处理依赖](../requirements-preprocessing.txt)。

```powershell
python -m traffic_preprocessing.a3_events --workers 2 --raw-dir data/raw/sitpet/tracks --raw-dir experiment/raw
python -m traffic_preprocessing.asof_pipeline
```

第一步校验原始文件哈希，逐日缓存事件和回放记录。中断后重跑第一步会复用相同协议下已校验的分区。第二步把校验通过的数据发布到 `data/preprocessed/sitpet_asof_v1/`。缓存和数据输出均为本地产物。

## 产物

| 文件 | 用途 |
| --- | --- |
| `vehicle_entry_events.csv.gz` | 入区、确认、可用时间和来源分区。确认时间或可用时间为 −1 表示该轨迹未通过 A3 确认。 |
| `inputs_asof_all_origins.csv.gz`、`targets_reference_all_origins.csv.gz` | 完整 UTC 网格上的历史输入和未来参考目标。覆盖不合格的计数字段留空。 |
| `sample_audit.csv.gz`、`split_index.csv.gz` | 入选条件、排除原因、所用事件的最晚可用时间及样本归属。 |
| `inputs_*.csv.gz`、`X_*_unscaled.csv.gz`、`X_*_standardized.csv.gz`、`y_*.csv.gz` | 各集合的业务输入、两种模型输入和四列车流目标。1–4 月训练、5 月验证、6 月测试。完整历史和目标必须在各自集合内。 |
| `preprocessor.joblib`、`feature_schema.json`、`field_dictionary.json` | 处理器、字段顺序和含义。变换只用训练期拟合，输入为四段历史车流和日历。 |
| `quality_report.json`、`monthly_event_audit.csv.gz`、`source_receipts.json`、`manifest.json` | 样本筛选、按月和方向的参考差异、分区校验和输出哈希。 |

代码会核对全半年档案参考计数、已发布的 v1/v2 A3 历史快照和 3 月复核误差，并检查输入和目标的时间对齐。后续可使用 `traffic_preprocessing.asof_pipeline.transform_main` 和本地保存的处理器复现变换。

## 本次半年重建

181 个原始分区共读取 2,555,395,496 行。17,376 个预测起点中，10,722 个满足完整样本条件，其中训练 7,031 条、验证 1,851 条、测试 1,840 条。输入编码后有 27 列，四个方向的参考目标保持原值。

四进口全半年档案参考计数完全复现。15,232 个已发布的 v1/v2 历史计数和 3 月 401 个起点的基线误差均复现，时间检查中使用晚到事件的窗口为 0 个。档案参考车辆的 A3 确认比例为 99.57%，覆盖合格时段的最终计数与参考平均相差 1.659 辆/方向/15 分钟。这些数字衡量与档案参考的差异。
