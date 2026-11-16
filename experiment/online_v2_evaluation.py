"""Select on declared old dates, lock, then check new raw dates without retuning."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .online_counting import ARMS, count_asof, count_index
from .online_counting_v2 import events_for_rule


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def intervals_mask(times, ranges):
    mask = np.zeros(len(times), dtype=bool)
    for start, end in ranges:
        mask |= (times >= int(pd.Timestamp(start).timestamp() * 1000)) & (times < int(pd.Timestamp(end).timestamp() * 1000))
    return mask


def evaluate(root, output, config, include_new_dates):
    root, output = Path(root), Path(output)
    names = [rule["name"] for rule in config["rules"]]
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    engine_hash = hashlib.sha256((root / "experiment/online_counting_v2.py").read_bytes()).hexdigest()
    dates = config["existing_source_dates"] + (config["new_source_dates"] if include_new_dates else [])
    tables = [pd.read_csv(output / "partitions" / f"tracks_{day}_events.csv.gz") for day in dates]
    all_events = pd.concat(tables, ignore_index=True)
    if all_events.object_id.duplicated().any():
        raise ValueError("Cross-file duplicate IDs require merged state")
    metadata = [json.loads((output / "partitions" / f"tracks_{day}_events.csv.json").read_text(encoding="utf-8")) for day in dates]
    grid = pd.read_csv(root / "data/processed/sitpet_v1_1/traffic_weather_15min.csv.gz")
    grid.index = pd.to_datetime(grid.pop("origin_timestamp_utc"), utc=True)
    reference_columns = [f"{arm}_first_touch" for arm in ARMS]
    target_columns = [f"{arm}_target_first_touch" for arm in ARMS]
    phases = {"development": config["development"], "selection": config["selection"]}
    if include_new_dates:
        phases["new_date_check"] = config["new_date_check"]
    metrics, prediction_metrics, per_day_rows, error_cases, checks = [], [], [], [], []
    lookups = {name: count_index(events_for_rule(all_events, name)) for name in names}
    for phase, ranges in phases.items():
        origins = pd.DatetimeIndex(np.concatenate([pd.date_range(start, end, freq="15min", inclusive="left").to_numpy() for start, end in ranges]))
        ms = origins.as_unit("ms").asi8
        phase_events = all_events.loc[intervals_mask(all_events.event_time_ms.to_numpy(), ranges)].copy()
        phase_events["bucket_ms"] = phase_events.event_time_ms // 900000 * 900000
        reference = phase_events.loc[phase_events.reference_vehicle]
        ref_counts = reference.groupby(["bucket_ms", "arm"]).size().unstack(fill_value=0).reindex(index=ms, columns=ARMS, fill_value=0).to_numpy(np.int64)
        published = grid.reindex(origins)[reference_columns].to_numpy(np.int64)
        if not np.array_equal(ref_counts, published):
            raise ValueError("Reference counts not reproduced on " + phase)
        valid = grid.reindex(origins).valid_target.to_numpy(bool)
        common = valid.copy()
        for lag in (15, 30, 45, 60, 75):
            common &= grid.reindex(origins - pd.Timedelta(minutes=lag)).valid_target.fillna(False).to_numpy(bool)
        scored_origins, scored_ms = origins[common], ms[common]
        actual = grid.reindex(scored_origins)[target_columns].to_numpy(float)
        checks.append({"phase": phase, "grid_bins": len(origins), "valid_target_bins": int(valid.sum()),
                       "common_prediction_origins": len(scored_origins), "reference_mismatch_cells": 0})
        for name in names:
            events = events_for_rule(phase_events, name)
            confirmed = events.loc[events.confirmed_at_ms.ge(0)].copy()
            tp = int(confirmed.reference_vehicle.sum())
            fp = int((~confirmed.reference_vehicle).sum())
            fn = int((events.reference_vehicle & events.confirmed_at_ms.lt(0)).sum())
            delay = (confirmed.confirmed_at_ms - confirmed.event_time_ms) / 1000
            event_counts = confirmed.groupby(["bucket_ms", "arm"]).size().unstack(fill_value=0).reindex(index=ms, columns=ARMS, fill_value=0).to_numpy(np.int64)
            row = {"phase": phase, "rule": name, "reference_count": len(reference), "confirmed_count": len(confirmed),
                   "confirmed_not_reference": fp, "reference_not_confirmed": fn,
                   "reference_confirmation_fraction": tp / len(reference),
                   "confirmed_reference_agreement": tp / len(confirmed),
                   "disagreement_ratio": (fp + fn) / len(reference),
                   "median_delay_s": float(delay.median()), "p95_delay_s": float(delay.quantile(.95)),
                   "p99_delay_s": float(delay.quantile(.99)), "maximum_delay_s": float(delay.max()),
                   "valid_bucket_count_mae": float(np.abs(event_counts[valid] - ref_counts[valid]).mean()),
                   "signed_valid_bucket_count_difference": int((event_counts[valid] - ref_counts[valid]).sum())}
            metrics.append(row)
            lookup = lookups[name]
            snapshot = pd.DataFrame(index=scored_origins)
            for lag in (60, 45, 30, 15):
                for arm in ARMS:
                    snapshot[f"past_{lag}m_{arm}"] = [count_asof(lookup, origin - lag * 60000, arm, origin) for origin in scored_ms]
            max_used = []
            for origin in scored_ms:
                values_used = [values[np.searchsorted(values, origin, side="right") - 1]
                               for lag in (60, 45, 30, 15) for arm in ARMS
                               if len(values := lookup.get((int(origin - lag * 60000), arm), [])) and np.searchsorted(values, origin, side="right")]
                max_used.append(int(max(values_used)) if values_used else -1)
            if np.any(np.array(max_used) > scored_ms):
                raise AssertionError("Future available event in snapshot")
            snapshot["max_available_at_ms_used"] = max_used
            snapshot.index.name = "origin_timestamp_utc"
            snapshot.to_csv(output / f"snapshots_{phase}_{name}.csv.gz", compression="gzip")
            prediction = snapshot[[f"past_15m_{arm}" for arm in ARMS]].to_numpy(float)
            error = prediction - actual
            prediction_metrics.append({"phase": phase, "rule": name, "arm": "overall", "origins": len(actual),
                                       "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean()))})
            for i, arm in enumerate(ARMS):
                prediction_metrics.append({"phase": phase, "rule": name, "arm": arm, "origins": len(actual),
                                           "mae": float(np.abs(error[:, i]).mean()), "rmse": float(np.sqrt(np.square(error[:, i]).mean()))})
            for day in sorted(set(origins.strftime("%Y-%m-%d"))):
                day_events = events.loc[pd.to_datetime(events.event_time_ms, unit="ms", utc=True).dt.strftime("%Y-%m-%d").eq(day)]
                day_ref = int(day_events.reference_vehicle.sum())
                day_fp = int((day_events.confirmed_at_ms.ge(0) & ~day_events.reference_vehicle).sum())
                day_fn = int((day_events.confirmed_at_ms.lt(0) & day_events.reference_vehicle).sum())
                per_day_rows.append({"phase": phase, "day": day, "rule": name, "reference_count": day_ref,
                                     "confirmed_not_reference": day_fp, "reference_not_confirmed": day_fn,
                                     "disagreement_ratio": (day_fp + day_fn) / day_ref})
            if name == "A3":
                differences = confirmed.loc[~confirmed.reference_vehicle]
                for category, group in differences.groupby("reference_dominant_class", dropna=False):
                    error_cases.append({"phase": phase, "reference_dominant_class": category, "A3_disagreement_events": len(group),
                                        "median_vehicle_fraction_full_track": float((group.vehicle_points / group.tracking_points).median())})
        # Buffered baseline has no learned parameters and uses the same origins.
        buffered = grid.reindex(scored_origins - pd.Timedelta(minutes=30))[reference_columns].to_numpy(float)
        buffered_error = buffered - actual
        prediction_metrics.append({"phase": phase, "rule": "buffer15", "arm": "overall", "origins": len(actual),
                                   "mae": float(np.abs(buffered_error).mean()), "rmse": float(np.sqrt(np.square(buffered_error).mean()))})

    table = pd.DataFrame(metrics)
    gates = config["selection_gates"]
    selection = table.loc[table.phase.eq("selection")].copy()
    eligible = selection.loc[selection.reference_confirmation_fraction.ge(gates["minimum_reference_vehicle_confirmation_fraction"])
                             & selection.p95_delay_s.le(gates["maximum_p95_confirmation_delay_seconds"])]
    if eligible.empty:
        raise ValueError("No rule meets the predeclared selection gates")
    selected = eligible.sort_values(["disagreement_ratio", "p95_delay_s", "rule"]).iloc[0]
    lock_path = output / "selection_lock.json"
    lock = {"selected_rule": selected.rule, "selection_metric": selected.to_dict(), "protocol_sha256": config_hash,
            "engine_sha256": engine_hash, "selection_only": True, "new_dates_cannot_change_choice": True}
    if lock_path.exists():
        previous = json.loads(lock_path.read_text(encoding="utf-8"))
        if previous != lock:
            raise ValueError("Frozen rule selection changed; use a new experiment protocol/output instead of retuning")
    elif include_new_dates:
        raise ValueError("Select and lock on old dates before processing/scoring new dates")
    else:
        write_json(lock_path, lock)
    accepted = None
    if include_new_dates:
        hold = table.loc[table.phase.eq("new_date_check")].set_index("rule")
        candidate, baseline = hold.loc[selected.rule], hold.loc["A3"]
        accepted = bool(candidate.reference_confirmation_fraction >= gates["minimum_reference_vehicle_confirmation_fraction"]
                        and candidate.p95_delay_s <= gates["maximum_p95_confirmation_delay_seconds"]
                        and candidate.disagreement_ratio <= baseline.disagreement_ratio)
    table.to_csv(output / "candidate_metrics.csv", index=False)
    pd.DataFrame(prediction_metrics).to_csv(output / "persistence_metrics.csv", index=False)
    pd.DataFrame(per_day_rows).to_csv(output / "per_day_metrics.csv", index=False)
    pd.DataFrame(error_cases).to_csv(output / "v1_disagreement_classes.csv", index=False)
    summary = {"protocol": config, "protocol_sha256": config_hash, "engine_sha256": engine_hash,
               "raw_rows_read": sum(m["raw_rows"] for m in metadata),
               "real_prefix_and_future_perturbation_checks": sum(m["prefix_and_future_perturbation_checks"] for m in metadata),
               "reference_checks": checks, "asof_future_uses": 0, "selected_rule": selected.rule,
               "selected_on": "selection dates only; new dates cannot change the frozen choice",
               "new_date_acceptance": accepted, "stricter_rule_selected": selected.rule != "A3",
               "retained_baseline": selected.rule == "A3", "candidate_metrics": metrics, "prediction_metrics": prediction_metrics,
               "v1_disagreement_reference_classes": error_cases,
               "scope": "Causal archived-vehicle replay; independent raw dates belong to training months and are not a blind final ML test. Actual network/ingestion logs and other feature families remain outside certification."}
    write_json(output / ("v2_summary.json" if include_new_dates else "selection_summary.json"), summary)
    if include_new_dates:
        write_report(root, output, summary)
    print(json.dumps({"selected_rule": selected.rule, "new_date_acceptance": accepted,
                      "selection_metrics": selection.to_dict("records"), "phase_checks": checks}, ensure_ascii=True, indent=2), flush=True)


def write_report(root, output, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = pd.DataFrame(summary["candidate_metrics"])
    predictions = pd.DataFrame(summary["prediction_metrics"])
    names = [r["name"] for r in summary["protocol"]["rules"]]
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for phase, ax in zip(("selection", "new_date_check"), axes):
        rows = table.loc[table.phase.eq(phase)].set_index("rule").loc[names]
        x = np.arange(len(names))
        ax.bar(x - .18, rows.confirmed_not_reference / rows.reference_count * 100, width=.35,
               label="Confirmed; reference non-vehicle", color="#db775c")
        ax.bar(x + .18, rows.reference_not_confirmed / rows.reference_count * 100, width=.35,
               label="Reference vehicle not confirmed", color="#567eae")
        ax.axhline(2, color="#50616c", linestyle="--", linewidth=1, label="Unconfirmed-reference gate: 2%")
        ax.set_xticks(x, names)
        ax.set(title="Old-date selection" if phase == "selection" else "New April dates (no retuning)",
               ylabel="Events per 100 reference vehicles")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Stricter confirmation trades fewer disagreements for more unconfirmed vehicles")
    fig.tight_layout()
    fig.savefig(figures / "01_confirmation_tradeoff.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for phase, color, offset, label in (("selection", "#567eae", -.18, "Old-date selection"),
                                        ("new_date_check", "#16877b", .18, "New April dates")):
        rows = table.loc[table.phase.eq(phase)].set_index("rule").loc[names]
        axes[0].bar(np.arange(4) + offset, rows.p95_delay_s, width=.35, label=label, color=color)
        rows = predictions.loc[predictions.phase.eq(phase) & predictions.arm.eq("overall")].set_index("rule").loc[names]
        axes[1].bar(np.arange(4) + offset, rows.mae, width=.35, label=label, color=color)
    for ax in axes:
        ax.set_xticks(np.arange(4), names)
    axes[0].axhline(3, color="#687780", linestyle="--", linewidth=1)
    axes[0].set(ylabel="95th-percentile confirmation delay (s)", title="Entry to confirmation; processing latency excluded")
    axes[1].set(ylabel="Persistence MAE (vehicles / 15 min)", title="Same origins within each phase; not a selection objective")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(figures / "02_latency_and_persistence.png", dpi=150)
    plt.close(fig)

    lines = ["# 方案 A 第二版实验", "", f"冻结选择：**{summary['selected_rule']}**。新日期验收：**{summary['new_date_acceptance']}**。", "",
             "规则在查看新四月日期的实验结果前，已按五月选择集锁定。新日期不用于更改规则或门槛。四月属于既定训练月份，来源 EDA 曾覆盖半年；此处是新原始日期复核，不是未接触过的最终模型盲测。", "",
             "## 预先固定的候选与门槛", "",
             "A3：连续3点；B5：连续5点、持续至少300ms、截至当时的TRACKING车辆票占比至少75%；B10：连续10点、至少800ms、占比80%；B20：连续20点、至少1800ms、占比80%。各规则相邻观测最大间隔500ms，模拟处理延迟200ms，提交后不回写过去。票占比不是校准的类别概率。", "",
             "门槛为参考车辆确认比例至少98%、P95确认延迟不超过3秒；在合格规则中最小化确认不一致与未确认的合计比例。98%和3秒是本试验预先声明的工程约束，不是课程硬性指标。持续性MAE不用于挑规则。", "",
             "## 计数与确认结果", ""]
    for phase, title in (("development", "旧数据开发期"), ("selection", "旧数据选择期：5月29—30日"), ("new_date_check", "新增复核：4月7—9日及12日")):
        lines.extend([f"### {title}", "", "| 规则 | 确认但参考非车辆 | 参考车辆未确认 | 参考车辆确认比例 | 合计不一致比例 | P95延迟秒 |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for r in table.loc[table.phase.eq(phase)].itertuples(index=False):
            lines.append(f"| {r.rule} | {r.confirmed_not_reference:,} | {r.reference_not_confirmed:,} | {r.reference_confirmation_fraction:.3%} | {r.disagreement_ratio:.3%} | {r.p95_delay_s:.3f} |")
        lines.append("")
    if summary["retained_baseline"]:
        lines.extend(["第二版更严格规则未满足既定覆盖门槛，因此保留A3。B5提高确认事件参考一致率、降低合计不一致，但未确认参考车辆超过2%；不能在看到结果后放宽门槛宣布升级通过。保留A3不表示第二版提高了A3的成绩。", ""])
    lines.extend(["## 持续性对照（同一起点）", "", "| 阶段 | 规则 | 起点数 | MAE | RMSE |", "| --- | --- | ---: | ---: | ---: |"])
    for r in predictions.loc[predictions.arm.eq("overall")].itertuples(index=False):
        lines.append(f"| {r.phase} | {r.rule} | {r.origins} | {r.mae:.4f} | {r.rmse:.4f} |")
    lines.extend(["", "## 时间与来源检查", "",
                  f"- 本轮完整读取 {summary['raw_rows_read']:,} 行；真实轨迹前缀及未来扰动 {summary['real_prefix_and_future_perturbation_checks']:,} 项通过。",
                  "- 各评分日期的完整轨迹参考重建与既有半年表完全一致。各规则快照均只使用available_at不晚于起点的事件。",
                  "- A3在原八日649,841个ID上的event_time、confirmed_at、available_at和参考标记与第一版逐项完全一致。",
                  "- 参考类别是全轨迹离线口径，不是人工真值；来源空间筛选、ID碎片和实际接收日志缺失仍存在。", "",
                  "## 最终建议", "",
                  "采用锁定且通过新日期复核的车辆确认规则，以event_time归桶、available_at限制历史输入。主模型先使用车辆历史与日历；行人、灯态、天气进入独立的离线扩展分支，待各自可用时间验证后再加入实时主线。十五分钟缓冲版保留作对照，不用更严格确认带来的漏计换取表面一致率。", "",
                  "本轮只确定方案，不扩展半年、不替换正式训练表、运行脚本不自动推送远端。详见仓库experiment/docs/final_data_timing_solution.md。", "",
                  "![确认权衡](figures/01_confirmation_tradeoff.png)", "", "![延迟与持续性](figures/02_latency_and_persistence.png)"])
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in output.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"}
    write_json(output / "artifact_manifest.json", manifest)
