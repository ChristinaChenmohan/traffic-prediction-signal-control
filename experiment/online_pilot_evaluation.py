"""Evaluate the frozen causal-counter pilot without fitting a forecasting model."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .online_counting import ARMS, count_asof, count_index


def evaluate(root, output, config):
    root, output = Path(root), Path(output)
    metadata = json.loads((output / "extraction_manifest.json").read_text(encoding="utf-8"))
    engine_hash = hashlib.sha256((root / "experiment/online_counting.py").read_bytes()).hexdigest()
    targeted_path = output / "targeted_replay_audit.json"
    targeted = json.loads(targeted_path.read_text(encoding="utf-8")) if targeted_path.exists() else None
    if targeted is not None and (targeted["engine_sha256"] != engine_hash or targeted["failed"]):
        raise ValueError("Targeted replay audit is stale or contains failures")
    parts = sorted((output / "partitions").glob("*_events.csv.gz"))
    if len(parts) != len(metadata["partitions"]):
        raise ValueError("Unexpected event partitions in pilot cache")
    events = pd.concat([pd.read_csv(path) for path in parts], ignore_index=True)
    if events.object_id.duplicated().any():
        raise ValueError("IDs repeat across source files; a cross-partition state merge is required")
    start = pd.Timestamp(config["evaluation_start_utc"])
    end = pd.Timestamp(config["evaluation_end_utc_exclusive"])
    start_ms, end_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    week = events.loc[events.event_time_ms.ge(start_ms) & events.event_time_ms.lt(end_ms)].copy()
    week["bucket_ms"] = week.event_time_ms // 900000 * 900000
    confirmed = week.loc[week.confirmed_at_ms.ge(0)].copy()
    reference = week.loc[week.reference_vehicle].copy()
    both = confirmed.loc[confirmed.reference_vehicle]
    if not (confirmed.available_at_ms.ge(confirmed.confirmed_at_ms) & confirmed.confirmed_at_ms.ge(confirmed.event_time_ms)).all():
        raise ValueError("Invalid event/confirmation/availability order")

    grid = pd.read_csv(root / "data/processed/sitpet_v1_1/traffic_weather_15min.csv.gz")
    grid.index = pd.to_datetime(grid.pop("origin_timestamp_utc"), utc=True)
    origins = pd.date_range(start, end, freq="15min", inclusive="left")
    milliseconds = origins.as_unit("ms").asi8
    observed_week = grid.reindex(origins)
    reference_columns = [f"{arm}_first_touch" for arm in ARMS]

    def bucket_counts(frame):
        counts = frame.groupby(["bucket_ms", "arm"]).size().unstack(fill_value=0)
        return counts.reindex(index=milliseconds, columns=ARMS, fill_value=0).to_numpy(dtype=np.int64)

    replay_reference = bucket_counts(reference)
    published_reference = observed_week[reference_columns].to_numpy(np.int64)
    reference_mismatches = int(np.count_nonzero(replay_reference != published_reference))
    if reference_mismatches:
        raise ValueError(f"Full-track replay does not reproduce published counts: {reference_mismatches} arm/bucket cells")
    final_confirmed_counts = bucket_counts(confirmed)
    count_comparison = pd.DataFrame({"origin_timestamp_utc": np.repeat(origins, len(ARMS)),
                                    "arm": np.tile(ARMS, len(origins)),
                                    "valid_target": np.repeat(observed_week.valid_target.to_numpy(bool), len(ARMS)),
                                    "reference_count": replay_reference.ravel(),
                                    "final_prefix_rule_count": final_confirmed_counts.ravel()})
    count_comparison["difference"] = count_comparison.final_prefix_rule_count - count_comparison.reference_count
    count_comparison.to_csv(output / "reference_count_comparison.csv.gz", index=False, compression="gzip")

    # Common origins require the target and the union of both history profiles.
    # These archive quality masks select retrospective scoring samples only.
    shared = observed_week.valid_target.to_numpy(bool).copy()
    for lag in (15, 30, 45, 60, 75):
        shared &= grid.reindex(origins - pd.Timedelta(minutes=lag)).valid_target.fillna(False).to_numpy(bool)
    selected_origins = origins[shared]
    selected_ms = selected_origins.as_unit("ms").asi8
    if not len(selected_origins):
        raise ValueError("No shared coverage-qualified evaluation origins")
    actual = grid.reindex(selected_origins)[[f"{arm}_target_first_touch" for arm in ARMS]].to_numpy(float)
    archive_pred = grid.reindex(selected_origins - pd.Timedelta(minutes=15))[reference_columns].to_numpy(float)
    buffered_pred = grid.reindex(selected_origins - pd.Timedelta(minutes=30))[reference_columns].to_numpy(float)
    lookup = count_index(events)
    features = pd.DataFrame(index=selected_origins)
    maximum_used = []
    for lag in (60, 45, 30, 15):
        for arm in ARMS:
            features[f"past_{lag}m_{arm}_confirmed_by_origin"] = [count_asof(lookup, origin - lag * 60000, arm, origin) for origin in selected_ms]
    for origin in selected_ms:
        used = [values[np.searchsorted(values, origin, side="right") - 1]
                for lag in (60, 45, 30, 15) for arm in ARMS
                if len(values := lookup.get((int(origin - lag * 60000), arm), [])) and np.searchsorted(values, origin, side="right")]
        maximum_used.append(int(max(used)) if used else -1)
    late_used = int(np.count_nonzero(np.array(maximum_used) > selected_ms))
    if late_used:
        raise AssertionError("An as-of feature consumed a future-available event")
    scheme_pred = features[[f"past_15m_{arm}_confirmed_by_origin" for arm in ARMS]].to_numpy(float)
    snapshot = features.copy()
    snapshot.index.name = "origin_timestamp_utc"
    snapshot["max_available_at_ms_used"] = maximum_used
    for i, arm in enumerate(ARMS):
        snapshot[f"{arm}_target_reference"] = actual[:, i].astype(int)
    snapshot.to_csv(output / "asof_history_snapshots.csv.gz", compression="gzip")

    metrics = []
    for name, prediction in (("Archive immediate (timing risk)", archive_pred),
                             ("15-minute buffered persistence", buffered_pred),
                             ("Scheme A as-of persistence", scheme_pred)):
        error = prediction - actual
        for i, arm in enumerate(ARMS):
            metrics.append({"method": name, "arm": arm, "origins": len(actual),
                            "mae": float(np.abs(error[:, i]).mean()), "rmse": float(np.sqrt(np.square(error[:, i]).mean()))})
        metrics.append({"method": name, "arm": "overall", "origins": len(actual),
                        "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean()))})
    metric_table = pd.DataFrame(metrics)
    metric_table.to_csv(output / "persistence_metrics.csv", index=False)
    sensitivities = []
    next_boundary = (confirmed.event_time_ms // 900000 + 1) * 900000
    for latency in config["latency_sensitivity_ms"]:
        altered = count_index(events, latency)
        prediction = np.array([[count_asof(altered, origin - 900000, arm, origin) for arm in ARMS] for origin in selected_ms])
        sensitivities.append({"assumed_processing_latency_ms": latency,
                              "confirmed_after_event_bucket_end": int((confirmed.confirmed_at_ms + latency > next_boundary).sum()),
                              "mae_same_origins": float(np.abs(prediction - actual).mean()),
                              "rmse_same_origins": float(np.sqrt(np.square(prediction - actual).mean()))})
    pd.DataFrame(sensitivities).to_csv(output / "processing_latency_sensitivity.csv", index=False)

    delay = (confirmed.confirmed_at_ms - confirmed.event_time_ms) / 1000
    delays = {name: float(delay.quantile(q)) for name, q in (("median", .5), ("p90", .9), ("p95", .95), ("p99", .99))}
    delays["maximum"] = float(delay.max())
    valid_differences = count_comparison.loc[count_comparison.valid_target, "difference"]
    direction_differences = []
    for arm, group in count_comparison.loc[count_comparison.valid_target].groupby("arm"):
        reference_total = int(group.reference_count.sum())
        direction_differences.append({"arm": arm, "reference_total": reference_total,
                                      "signed_count_difference": int(group.difference.sum()),
                                      "relative_signed_difference": float(group.difference.sum() / reference_total),
                                      "mean_abs_bucket_difference": float(group.difference.abs().mean())})
    comparison = {
        "reference_vehicle_entries": len(reference), "causally_confirmed_entries": len(confirmed),
        "confirmed_and_reference_vehicle": len(both),
        "confirmed_but_not_reference_vehicle": int((~confirmed.reference_vehicle).sum()),
        "reference_vehicle_not_confirmed": int((week.reference_vehicle & week.confirmed_at_ms.lt(0)).sum()),
        "confirmation_reference_agreement": len(both) / len(confirmed),
        "reference_vehicle_confirmed_fraction": len(both) / len(reference),
        "ambiguous_first_entries": int(week.ambiguous_first_entry.sum()),
        "mean_abs_final_bucket_count_difference_valid_bins": float(valid_differences.abs().mean()),
        "maximum_abs_final_bucket_count_difference_valid_bins": int(valid_differences.abs().max()),
    }
    # Reindex the full grid for a correct prior bucket even at the week boundary.
    original_late = grid.reindex(selected_origins - pd.Timedelta(minutes=15)).last_counted_track_end_ms.to_numpy(float)
    summary = {
        "protocol": config, "raw_rows": metadata["raw_rows"], "source_partitions": len(parts),
        "unique_raw_track_ids": len(events), "week_observed_first_entries_all_classes": len(week),
        "week_grid_bins": len(origins), "week_coverage_valid_target_bins": int(observed_week.valid_target.sum()),
        "shared_evaluation_origins": len(selected_origins),
        "full_track_reference_mismatched_arm_bins": reference_mismatches,
        "real_track_prefix_and_future_perturbation_checks": metadata["prefix_checks"],
        "targeted_replay_audit": targeted,
        "counter_implementation_sha256": engine_hash,
        "analysis_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "asof_windows_using_future_available_events": late_used,
        "archive_immediate_windows_with_late_vehicle_track": int((original_late > selected_ms).sum()),
        "confirmation_delay_seconds": delays, "reference_comparison": comparison,
        "per_direction_count_differences": direction_differences,
        "persistence_overall": metric_table.loc[metric_table.arm.eq("overall")].to_dict("records"),
        "processing_latency_sensitivity": sensitivities,
        "verdict": "Causal vehicle-prefix replay passed; reference agreement and prediction trade-offs must be reviewed before expansion",
        "real_world_live_availability_certified": False,
        "limitations": ["availability uses observation timestamps plus assumed processing latency, without actual ingestion logs",
                        "published tracks are spatially selected and IDs can fragment; full-track reference is not manual ground truth",
                        "pilot dates were used for development and include June; results are not a final held-out model test",
                        "pedestrian, weather and signal actual availability are outside this vehicle-only pilot",
                        "archive quality masks select retrospective scoring windows, not future information available at runtime"],
    }
    (output / "pilot_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    ordered = np.sort(delay.to_numpy())
    ax.plot(ordered, np.arange(1, len(ordered) + 1) / len(ordered) * 100, color="#16877b")
    ax.set_xscale("symlog", linthresh=1)
    ax.axvline(delays["p95"], color="#db775c", linestyle="--", label=f"95th percentile: {delays['p95']:.3f}s")
    ax.set(xlabel="Confirmation minus first-entry time (s; linear up to 1s, then log)", ylabel="Confirmed entries (%)",
           title="Scheme A: confirmation delay across local week")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "01_confirmation_delay.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for i, (arm, ax) in enumerate(zip(ARMS, axes.flat)):
        valid = observed_week.valid_target.to_numpy(bool)
        x, y = replay_reference[valid, i], final_confirmed_counts[valid, i]
        ax.scatter(x, y, s=10, alpha=.4, color="#16877b")
        limit = max(x.max(), y.max()) + 2
        ax.plot([0, limit], [0, limit], color="#526170", linestyle="--")
        ax.set(title=arm.title(), xlabel="Full-track reference count", ylabel="Final prefix-rule count", xlim=(0, limit), ylim=(0, limit))
    fig.suptitle("Event-time bucket counts; reference agreement is not ground-truth accuracy")
    fig.tight_layout()
    fig.savefig(figures / "02_reference_count_agreement.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    methods = metric_table.method.unique()
    for j, (method, color) in enumerate(zip(methods, ("#db775c", "#567eae", "#16877b"))):
        values = metric_table.loc[metric_table.method.eq(method) & metric_table.arm.ne("overall"), "mae"]
        ax.bar(np.arange(4) + (j - 1) * .25, values, width=.24, label=method, color=color)
    ax.set_xticks(range(4), [a.title() for a in ARMS])
    ax.set(ylabel="Persistence MAE (vehicles / 15 min)", title=f"Same {len(selected_origins)} evaluation origins; no forecasting model fitted")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(figures / "03_persistence_comparison.png", dpi=150)
    plt.close(fig)

    overall = summary["persistence_overall"]
    lines = ["# 方案 A 本地八日试验结果", "", "本报告为车辆档案回放诊断，未替换正式数据集，未训练预测模型。", "",
             "## 时间与复现检查", "",
             f"- 完整读取并校验 {len(parts)} 个源分区、{metadata['raw_rows']:,} 行；跨文件 ID 唯一。",
             f"- 全轨迹参考重建与已有半年表对照：{reference_mismatches} 个方向/时段不一致。",
             f"- 真实轨迹前缀重算及未来扰动：{metadata['prefix_checks']} 项通过。",
             f"- 补充定向案例审查：{targeted['unique_tracks'] if targeted else 0} 个轨迹、{targeted['checks'] if targeted else 0} 项检查通过；覆盖跨桶迟确认、参考类别不一致、未确认及长延迟。按模拟接收时间截断，并扰动尚未收到的观测。",
             f"- {len(selected_origins)} 个共同起点中，方案 A 使用 available_at 晚于起点的事件：{late_used} 个窗口。",
             f"- 同批起点的原档案最近桶含晚结束车辆：{summary['archive_immediate_windows_with_late_vehicle_track']} 个窗口。", "",
             "## 确认与计数变化", "",
             f"- 全轨迹参考车辆 {len(reference):,} 个；方案 A 确认 {len(confirmed):,} 个。",
             f"- 两者共同 {len(both):,} 个；A 确认但参考非车辆 {comparison['confirmed_but_not_reference_vehicle']:,} 个；参考车辆未被 A 确认 {comparison['reference_vehicle_not_confirmed']:,} 个。",
             f"- 确认延迟（相对进入时间）中位数 {delays['median']:.3f}s，P95 {delays['p95']:.3f}s，P99 {delays['p99']:.3f}s，最大 {delays['maximum']:.3f}s。",
             f"- 覆盖合格桶的最终计数平均绝对差 {comparison['mean_abs_final_bucket_count_difference_valid_bins']:.3f} 辆/方向/十五分钟。",
             "- 中位确认延迟为零是因为不少对象在进入进口区域之前已满足连续车辆观测条件；不代表系统没有处理耗时。默认另加 200ms 模拟处理延迟。",
             "- 上述是与全轨迹参考的一致性，不是人工标注的识别准确率。", "",
             "## 同起点持续性基线", "", "| 方法 | MAE | RMSE |", "| --- | ---: | ---: |"]
    lines.extend(f"| {r['method']} | {r['mae']:.4f} | {r['rmse']:.4f} |" for r in overall)
    lines.extend(["", "| 方向 | 十五分钟缓冲 MAE | 方案 A MAE |", "| --- | ---: | ---: |"])
    for arm in ARMS:
        old = metric_table.loc[metric_table.method.eq("15-minute buffered persistence") & metric_table.arm.eq(arm), "mae"].iloc[0]
        new = metric_table.loc[metric_table.method.eq("Scheme A as-of persistence") & metric_table.arm.eq(arm), "mae"].iloc[0]
        lines.append(f"| {arm} | {old:.4f} | {new:.4f} |")
    lines.extend(["", "原档案即时计数含时间风险，只作诊断参照。方案 A 与十五分钟缓冲使用不同新鲜度的历史；本表不能单独隔离分类规则和历史新鲜度的贡献，也不代表训练模型的最终成绩。", "",
                  "## 处理延迟敏感性（模拟假设）", "", "| 延迟 ms | 进入桶结束后确认可用的事件 | MAE |", "| ---: | ---: | ---: |"])
    lines.extend(f"| {r['assumed_processing_latency_ms']} | {r['confirmed_after_event_bucket_end']} | {r['mae_same_origins']:.4f} |" for r in sensitivities)
    lines.extend(["", "处理延迟敏感性用于描述输入变化，不按本周 MAE 选择延迟。较长延迟可能偶然抵消偏高计数，不能据此推断真实系统更可靠。", "",
                  "## 建议与验收边界", "",
                  "建议保留方案 A 作为后续候选：车辆前缀计数的因果修复有证据，整体持续性基线在本周有所改善；北、东方向没有改善，并有与全轨迹参考不一致的确认。先检查这些类别不一致案例、再用独立时段检验规则，暂不直接替换半年数据。不根据本周结果默默调整三点确认阈值。", "",
                  "车辆前缀计数在模拟时钟下的因果检查通过。真实接收延迟、发布筛选、行人、天气、灯态并未因此通过实时验收；暂不扩展半年，不改正式特征，运行脚本不自动推送远端。", "",
                  "![确认延迟](figures/01_confirmation_delay.png)", "", "![计数一致性](figures/02_reference_count_agreement.png)", "", "![共同窗口的持续性基线](figures/03_persistence_comparison.png)"])
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    artifacts = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in output.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"}
    (output / "artifact_manifest.json").write_text(json.dumps(artifacts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"shared_origins": len(selected_origins), "late_used": late_used,
                      "reference_comparison": comparison, "confirmation_delay_seconds": delays,
                      "persistence_overall": overall, "report": str(output / "REPORT.md")}, ensure_ascii=True, indent=2), flush=True)
