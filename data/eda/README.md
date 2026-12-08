# A 组 EDA 数据

这四张 CSV 直接从仓库的 1–6 月成品 ZIP 导出，可以用 Excel、Python 或 R 读取。原始逐车字段和单条修订证据仍在各月 ZIP 内。

## 按想画的图选文件

- [traffic_by_approach_15min.csv](traffic_by_approach_15min.csv) 有 **69,504 行**，每行是一个进口在一个 15 分钟窗口内的数据。画转向分布、车流趋势或小时热力图时，先选 `vehicle_coverage_ok=True`，再使用 `left`、`straight`、`right`。用 `weekday_local`、`hour_local` 分组可画工作日和周末的日内曲线。
- [coverage_monthly.csv](coverage_monthly.csv) 是按 UTC 月份与进口汇总的修订前后覆盖率。画北口、西口覆盖率时选 `coverage_before_pct` 和 `coverage_after_pct`。`approach=all` 是四进口合计，`month_utc=all` 是六个月合计；做进一步聚合时先筛掉已有合计行。
- [repairs_monthly.csv](repairs_monthly.csv) 按月、进口、修订规则和修订后的转向分组。适合画规则分布和受影响的方向。未出现的组合没有获准修订记录。
- [window_availability_monthly.csv](window_availability_monthly.csv) 按月统计车辆、行人及两者都合格的窗口数和比例。画缺测图用这张表，每个 15 分钟窗只算一次。

## 逐窗明细的字段

- **时间**：`entry_bin_utc` 是 UTC 窗口起点，与月度成品中的车流和质量表一致。`timestamp_local` 是同一时刻的维也纳时间，保留夏令时偏移。`weekday_local` 从 0 到 6 表示周一到周日。月度汇总按 `month_utc` 分桶，日内曲线使用本地时间。
- **进口和方向**：`approach=north` 表示车辆从北进口进入。左、直、右按车辆行驶方向定义。
- **用于画车流的计数**：`left`、`straight`、`right` 的单位是辆/进口/15 分钟。通过观测检查的窗口中，0 表示当窗没有这类已分类车辆。空白表示当窗没有通过车辆观测检查。
- **观测核对用计数**：`left_observed`、`straight_observed`、`right_observed` 保留实际记录到的分类数量，包括不合格窗中仍观察到的车辆。它们适合排查缺测和修订。未通过车辆观测检查的窗只做质量诊断。
- **进口台账**：`inlet_events = classified_after + unresolved_after + u_turn`。`classified_after` 是三个 `_observed` 计数之和，`unresolved_after` 是修订后仍未知的车辆数。`approved_repairs` 是同一进口同一窗中获准补回转向的记录数。`classified_before = classified_after - approved_repairs`，`unresolved_before = unresolved_after + approved_repairs`。
- **覆盖率**：`classification_coverage_pct = 100 × classified_after / inlet_events`，分母为 0 时留空。合并多个窗口时应先加总分子和分母再做除法。月表已使用这个加权口径。`coverage_gain_pp` 表示修订前后相差的百分点。
- **窗口观测质量**：`vehicle_coverage_ok` 来自每窗轨迹记录的时间间隔检查，辅助字段为 `observed_cycles` 和 `maximum_cycle_gap_ms`。同一个时间窗的这些字段在四个进口行上重复，统计窗口数时用 UTC 时间去重或使用月度可用性表。
- **行人**：`pedestrian_crosswalk_entries` 表示该进口斑马线在这个窗口的记录过街人数，空白保留缺测。`pedestrian_coverage_complete` 表示四条横道均有该窗计数。分析车流与行人关系时用两种质量标记均通过的窗。

## 解读和复现

北侧渠化道在主路口的北进口观察区之前分流。北口右转计数描述主路口观察范围，作图时请在北口右转旁标注这个范围。做跨月车流比较时同时标注各月的可用窗比例，避免把采样缺口解释成车流减少。

从仓库根目录重新生成这四张表：

```text
python data/preprocessing/scripts/export_eda.py
```

脚本使用项目的 Python 依赖，默认读取 `data/model_data/`，输出到 `data/eda/`。可用 `--data` 或 `--output` 指向其他目录。 [详细处理报告](../REPORT.md) · [月度成品包](../model_data/)
