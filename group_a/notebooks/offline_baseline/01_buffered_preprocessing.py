# %% [markdown]
# # SIT-PET 数据预处理
#
# 本 Notebook 完成：质量核对 → X/y 整理 → 时间划分 → 编码 → 训练集拟合标准化 → 导出。
# 分布、相关性等 EDA 由组员完成；这里用处理诊断图解释时间修正、样本筛选与标准化。
# 不做预测模型训练、不增加目标标签、不按统计极值删除繁忙高峰。
#
# **时间定义**：四目标仍为起点后 15 分钟观测车流。原始类别依据完整轨迹确认，
# 所以本版使用 15 分钟观测缓冲：09:00 预测时，历史输入为 07:45—08:45，目标为 09:00—09:15。
# 这是一份带缓冲的任务版本，不能与原表的 08:00—09:00 历史窗口混用。
# 本阶段交付为**离线、带延迟历史的预处理版本**；车辆完成时间检查通过不等于所有输入已证明实时可得。
# 两轮原始轨迹试验后，车辆主线冻结为A3前缀确认与as-of历史查询；本 Notebook 保留为旧缓冲版对照。
# 最终方案见 `../../experiment/docs/final_data_timing_solution.md`，第二轮结果见 `../../experiment/notebooks/02_online_counting_v2.ipynb`。
#
# 在编辑器中选择项目 `.venv-preprocessing` 的 Python 内核，然后按顺序运行所有单元。

# %%
from pathlib import Path
import json
import sys

ROOT = next(
    p for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "group_a/configs/preprocessing.json").is_file()
    and (p / "traffic_preprocessing").is_dir()
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import sklearn
from IPython.display import Image, Markdown, display
from traffic_preprocessing.pipeline import (
    TARGETS, load_sources, build_windows,
    encode_cycles, fit_bundle, transform_inputs, source_dictionary, run,
)

CONFIG_PATH = ROOT / "group_a/configs/preprocessing.json"
config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
SOURCE = ROOT / config["source_directory"]
OUTPUT = ROOT / config["output_directory"]
FIGURES = ROOT / "group_a/notebooks/offline_baseline/figures"
FIGURES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def show_processing_figure(fig, filename):
    """Keep a reusable PNG and the same image embedded in the Notebook."""
    path = FIGURES / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    display(Image(filename=str(path)))
    plt.close(fig)


print("Python:", sys.version.split()[0])
print("pandas:", pd.__version__, "scikit-learn:", sklearn.__version__)
print("Observation buffer:", config["observation_buffer_minutes"], "minutes")

# %% [markdown]
# ## 1. 读取和检查来源
#
# 核对清单 SHA-256、时间网格、重复、计数与覆盖掩码、灯态时长、天气时间，
# 并核对已有窗口与原汇总网格的一致性。标签缺失不填补；输入与标签按时间键连接。
# 存在冲突时间键、负数车流或未来天气连接时直接报错，以便修复来源。

# %%
tables, checks = load_sources(SOURCE)
print(json.dumps(checks, indent=2))
display(pd.DataFrame([
    {"table": name, "rows": len(frame), "columns": len(frame.columns)}
    for name, frame in tables.items()
]))

# %% [markdown]
# ## 2. 区分输入、标签与检查字段
#
# 四目标是未来东、西、南、北进口首次触达轨迹数，单位为辆/15 分钟。
# 时间戳用于连接与日历转换；来源标识和质量标记用于筛选，不直接全部送入模型。

# %%
print("Targets:", TARGETS)
dictionary = pd.DataFrame(source_dictionary([
    "origin_timestamp_utc", *tables["windows"].columns,
]))
display(dictionary.groupby("role").size().rename("columns").to_frame())
display(dictionary.loc[dictionary.role.eq("target"), ["column", "unit"]])

# %% [markdown]
# ## 3. 检查观测可用时刻
#
# 每桶中最后一条已计车辆轨迹若在预测起点后才结束，该桶的最终分类结果就可能尚不可得。
# 原版 EDA 检查的是最近历史桶；下面复核它，并检查四个历史桶。
# 为避免样本变化混淆对比，缓冲前后的初步审计都使用**同一批原版起点**；
# 第 4 节再对实际保留的缓冲版样本单独验收。审计不用于挑选测试日期或调节缓冲参数。
#
# 此项只能说明已计车辆的记录完成时间，不能单独证明线上无泄漏。
# 观测区间早于起点、轨迹在起点前结束、数据在起点前真正可供系统读取，是不同的条件。
# 缺少历史或完成时间的记录单独计数，不能把缺测误判成已通过。

# %%
def vehicle_completion_audit(origins, offsets, label):
    """Audit archived counted-vehicle end times; this is not detector latency."""
    traffic = tables["traffic"]
    # Pandas indexes can use different resolutions: explicitly convert to ms.
    origin_ms = origins.as_unit("ms").asi8
    late = np.zeros(len(origins), dtype=bool)
    missing_history = np.zeros(len(origins), dtype=bool)
    missing_end = np.zeros(len(origins), dtype=bool)
    delays = {}
    for lag in offsets:
        keys = origins - pd.Timedelta(minutes=lag)
        historical = traffic.reindex(keys)
        end_ms = historical.last_counted_track_end_ms.to_numpy(float)
        nonempty = historical.all_first_touch.to_numpy(float) > 0
        recorded = nonempty & np.isfinite(end_ms)
        delay = (end_ms - origin_ms) / 1000
        late |= recorded & (delay > 0)
        missing_history |= ~keys.isin(traffic.index)
        missing_end |= nonempty & ~np.isfinite(end_ms)
        delays[f"lag_{lag}m"] = np.where(recorded, delay, np.nan)
    worst_delay = pd.DataFrame(delays, index=origins).max(axis=1)
    summary = {
        "audit": label, "origins": len(origins),
        "late_vehicle_windows": int(late.sum()),
        "missing_history_windows": int(missing_history.sum()),
        "missing_nonempty_end_windows": int(missing_end.sum()),
        "max_recorded_end_minus_origin_s": float(worst_delay.max()),
    }
    return summary, worst_delay


original_origins = tables["windows"].index
original_offsets = [60, 45, 30, 15]
buffered_offsets = [config["observation_buffer_minutes"] + lag for lag in original_offsets]
original_latest, original_latest_delay = vehicle_completion_audit(
    original_origins, [15], "Original: latest bucket (EDA scope)",
)
original_four, _ = vehicle_completion_audit(
    original_origins, original_offsets, "Original: all four buckets",
)
buffered_same_origins, _ = vehicle_completion_audit(
    original_origins, buffered_offsets, "Buffered: same original origins, four buckets",
)
display(pd.DataFrame([original_latest, original_four, buffered_same_origins]).round(3))
display(Markdown(
    f"原版最近桶：**{original_latest['late_vehicle_windows']:,} / {len(original_origins):,}** "
    f"个起点存在晚结束车辆，观测最大延迟为 **{original_latest_delay.max():.3f} 秒**。"
    "这说明最终离线计数存在实时可用性风险，尚未训练模型，因此不据此宣称已测出模型泄漏或精度虚高。"
    "该最大值属于本批档案统计，不能作为未来运行的延迟上限；缓冲与完成时间检查必须保留。"
))

# %% [markdown]
# ### 3.1 时间轴：历史变旧，预测目标保持在未来
#
# 以 11:00 为预测起点：原版使用 10:00—11:00；当前版使用 09:45—10:45，
# 留出 10:45—11:00 的观测缓冲。两版都预测 11:00—11:15。
# 这是输入新鲜度的取舍，不是在 11:15 才回头预测已经发生的 11:00—11:15。
# 图中缓冲由配置读取；本文示例对应默认 15 分钟配置。

# %%
buffer_minutes = config["observation_buffer_minutes"]
fig, ax = plt.subplots(figsize=(12, 3.8))
history_colors = ["#567eae", "#16877b"]
for y, offsets, color in zip([1, 0], [original_offsets, buffered_offsets], history_colors):
    for lag in offsets:
        ax.broken_barh([(-lag, 15)], (y - 0.17, 0.34), facecolors=color,
                       edgecolors="white", linewidth=1.5)
    ax.broken_barh([(0, 15)], (y - 0.17, 0.34), facecolors="#db775c")
    ax.text(7.5, y, "Target", ha="center", va="center", color="white", fontsize=9)
if buffer_minutes:
    ax.broken_barh([(-buffer_minutes, buffer_minutes)], (-0.17, 0.34),
                   facecolors="#fff0c4", edgecolors="#b27c19", hatch="///")
    ax.text(-buffer_minutes / 2, 0.34, "Observation buffer", ha="center", fontsize=9)
ax.axvline(0, color="#303b47", linestyle="--", linewidth=1.2)
ax.text(0, 1.45, "Prediction origin", ha="center", weight="bold")
ticks = np.arange(-max(buffered_offsets), 16, 15)
example_origin = pd.Timestamp("2025-01-15 11:00:00", tz="UTC")
ax.set_xticks(ticks, [(example_origin + pd.Timedelta(minutes=int(t))).strftime("%H:%M") for t in ticks])
ax.set_yticks([1, 0], ["Original history", f"Buffered history ({buffer_minutes} min)"])
ax.set(xlim=(-max(buffered_offsets) - 2, 18), ylim=(-0.5, 1.7),
       xlabel="Example UTC clock times; both versions predict the same future interval")
ax.set_title("History used for a prediction at 11:00", loc="left", weight="bold")
ax.legend(handles=[Patch(facecolor=history_colors[0], label="Original history"),
                   Patch(facecolor=history_colors[1], label="Configured history"),
                   Patch(facecolor="#db775c", label="Future target")],
          loc="upper left", bbox_to_anchor=(0, -0.3), ncol=3, frameon=False)
show_processing_figure(fig, "01_prediction_timeline.png")

# %% [markdown]
# ### 3.2 车辆完成时间审计图
#
# 左图在同一批原版起点上比较四桶历史，分母保持一致；这批起点未必都能通过缓冲版质量筛选。
# 右图复现组员 EDA 的最近桶时间差：正数表示车辆在预测起点后才结束。
# 零晚结束窗口只代表车辆完成时间代理通过，不代表行人、灯态、天气的真实发布延迟已经验证。

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
counts = [original_four["late_vehicle_windows"], buffered_same_origins["late_vehicle_windows"]]
bars = axes[0].bar(["Original history", f"History + {buffer_minutes} min buffer"],
                   counts, color=history_colors, width=0.55)
for bar, count in zip(bars, counts):
    axes[0].text(bar.get_x() + bar.get_width() / 2,
                 count + len(original_origins) * 0.025,
                 f"{count:,} / {len(original_origins):,}\n({count / len(original_origins):.1%})",
                 ha="center", va="bottom", weight="bold")
axes[0].set(ylim=(0, len(original_origins) * 1.2),
            ylabel="Origins with any late counted-vehicle track",
            title="Four-bucket audit: same original origins")
axes[1].hist(original_latest_delay.dropna(), bins=40, color=history_colors[0],
             edgecolor="white", linewidth=0.4)
axes[1].axvline(0, color="#343d46", linestyle="--", label="Prediction origin")
axes[1].text(0.97, 0.95, f"Observed maximum: {original_latest_delay.max():.3f} s",
             transform=axes[1].transAxes, ha="right", va="top", fontsize=9,
             bbox={"facecolor": "white", "edgecolor": "#d5dce3", "alpha": 0.95})
axes[1].set(xlabel="Recorded track end minus prediction origin (s)",
            ylabel="Number of original origins", title="Original latest bucket (EDA scope)")
axes[1].legend(loc="upper left", frameon=False)
fig.suptitle("Timing audit: vehicle track-end proxy", weight="bold")
fig.tight_layout(rect=(0, 0.05, 1, 0.95))
fig.text(0.5, 0.01, "Same-origin comparison; not an end-to-end real-time availability certificate.",
         ha="center", fontsize=9, color="#536171")
show_processing_figure(fig, "02_vehicle_timing_audit.png")

# %% [markdown]
# ### 3.3 其他输入仍需保留的限制
#
# | 输入或检查项 | 当前处理 | 尚不能证明的部分 |
# | --- | --- | --- |
# | 已计车辆轨迹 | 历史提前截止，并检查轨迹结束不晚于起点 | 档案结束时间不等于检测器实际发布时刻 |
# | 行人历史 | 同样移动历史桶并要求覆盖完整 | 没有逐轨迹完成时间，不能据此证明预测时已取得最终类别 |
# | 天气 | 按假设的一小时发布缓冲向过去匹配 | 未取得历史实际发布/修订时间日志 |
# | 灯态与发布筛选 | 保留缺口标记及完整性检查 | 回溯推断和筛选不能当作已验证的在线采集流程 |
# | 目标覆盖标记 | 用于离线样本筛选与评分 | 预测时不能提前知道未来目标是否覆盖合格 |
#
# 本 Notebook 验收离线带缓冲数据；若要宣称实时系统，需为每类输入验证 `available_at <= origin`。
# 持续性基线也必须使用同一套可用历史，不能用紧贴起点的原版计数与延迟版模型比较。

# %% [markdown]
# ## 4. 重建历史窗口并筛选质量
#
# 按完整网格重建过去四桶车流、灯态与行人；使用配置中的观测缓冲。
# 保留完整目标、天气、历史覆盖、灯态与行人覆盖、车辆完成代理以及分区边界均合格的样本。
# 高流量只要通过逻辑和覆盖检查就保留，不按分位数裁剪。

# %%
windows, sample_audit, funnel = build_windows(tables, config)
display(pd.DataFrame(funnel))
inputs = windows.drop(columns=TARGETS)
targets = windows[TARGETS]
assert targets.notna().all().all()
assert (targets >= 0).all().all()
assert not set(TARGETS).intersection(inputs.columns)
print("Retained rows:", len(windows))
print("Business input columns before encoding:", len(inputs.columns))
print("Missing business input values:", int(inputs.isna().sum().sum()))
print("No missing values means no actual imputation is required for the present dataset.")
current_timing, _ = vehicle_completion_audit(
    windows.index, buffered_offsets, "Retained buffered dataset: all four buckets",
)
display(pd.DataFrame([current_timing]).round(3))
for name in ("late_vehicle_windows", "missing_history_windows", "missing_nonempty_end_windows"):
    assert current_timing[name] == 0, f"Buffered vehicle timing check failed: {name}"
origin_comparison = {
    "shared_origins": int((sample_audit.retained & sample_audit.was_original_candidate).sum()),
    "original_only": int((~sample_audit.retained & sample_audit.was_original_candidate).sum()),
    "buffered_only": int((sample_audit.retained & ~sample_audit.was_original_candidate).sum()),
}
display(pd.Series(origin_comparison, name="origins").to_frame())

# %% [markdown]
# ### 4.1 质量筛选漏斗
#
# 每一步只统计上一步剩余样本中的新增剔除量，不能把不同检查项的缺失总量直接相加。
# 原版与缓冲版是重建后的不同样本池，不能只按总条数之差解释变化；上表提供起点对照。
# 目标缺测、历史覆盖或灯态不足可以导致离线样本剔除，真实高流量本身不是剔除理由。

# %%
check_labels = {
    "target_observed": "Target observed", "weather_available": "Weather matched (assumed availability)",
    "history_present": "Historical timestamps present", "history_observed": "Historical traffic observed",
    "signals_complete": "Historical signals complete", "pedestrians_complete": "Historical pedestrians complete",
    "counted_tracks_completed": "Counted vehicles completed", "history_inside_split": "History inside time split",
}
stage_names = ["Full UTC grid"] + [check_labels[row["check"]] for row in funnel]
remaining = [len(tables["traffic"])] + [row["remaining"] for row in funnel]
removed = [0] + [row["removed_at_step"] for row in funnel]
fig, ax = plt.subplots(figsize=(12, 5.5))
colors = ["#b4c6db"] * (len(remaining) - 1) + ["#16877b"]
ax.barh(stage_names, remaining, color=colors, height=0.65)
for i, (count, drop) in enumerate(zip(remaining, removed)):
    label = f"{count:,}" + (f"  (-{drop:,} at this step)" if drop else "")
    ax.text(count + remaining[0] * 0.015, i, label, va="center", fontsize=9)
ax.invert_yaxis()
ax.set(xlim=(0, remaining[0] * 1.32), xlabel="Remaining prediction origins",
       title="Buffered dataset: sequential quality checks")
fig.tight_layout()
show_processing_figure(fig, "03_quality_filter_funnel.png")

# %% [markdown]
# ## 5. 按时间划分
#
# 1—4 月训练、5 月验证、6 月测试。四个历史桶和目标桶均须处于所属分区。
# 先固定划分，再学习编码、缺失填补和标准化参数。与随机划分的住房练习作时序适配。

# %%
pieces = {}
for name, bounds in config["splits"].items():
    mask = sample_audit.loc[windows.index, "split"].eq(name)
    pieces[name] = inputs.loc[mask]

display(pd.DataFrame([
    {"split": name, "start_inclusive": bounds[0], "end_exclusive": bounds[1], "rows": len(pieces[name])}
    for name, bounds in config["splits"].items()
]))
assert pieces["train"].index.max() < pieces["validation"].index.min()
assert pieces["validation"].index.max() < pieces["test"].index.min()

# %% [markdown]
# ## 6. 编码与训练集拟合
#
# - 时刻与风向使用 sin/cos，表达周期关系；静风单列标记。
# - 星期使用 one-hot；周末和假日保留布尔数值。
# - 连续字段使用训练集中位数填补和 StandardScaler；当前完整数据没有实际填补。
# - 只根据训练集检查常量和完全重复特征；没有发现就不强行删列。
# - 同时导出编码未缩放与标准化两个版本，方便后续公平比较。

# %%
bundle = fit_bundle(pieces["train"], config)
encoded_train = encode_cycles(pieces["train"], config["local_timezone"])
X_train_unscaled = transform_inputs(pieces["train"], bundle, "unscaled")
X_train_scaled = transform_inputs(pieces["train"], bundle, "standardized")
print("Encoded candidate columns:", len(bundle["encoded_columns"]))
print("Selected model columns:", len(bundle["selected_columns"]))
print("Removed training constants/duplicates:", bundle["dropped_columns"])
display(pd.DataFrame([
    {"field": column, "training_mean_after_scaling": X_train_scaled[column].mean(),
     "training_std_after_scaling": X_train_scaled[column].std(ddof=0)}
    for column in bundle["continuous_columns"][:8]
    if column in X_train_scaled
]))

# %% [markdown]
# ### 6.1 标准化前后：仅展示训练期
#
# 选取历史东进口车流、气温、历史绿灯秒数，分别展示变换前后的训练分布。
# 连续字段量纲不同；StandardScaler 改变中心和尺度，不会自动把分布变成正态，也不删除高峰。
# 图只使用训练数据，不据此选择测试集、学习测试期统计量或声称模型精度已经改善。

# %%
oldest_lag = max(buffered_offsets)
scale_examples = [
    (f"past_{oldest_lag}m_east_first_touch", f"East flow, lag {oldest_lag} min", "Vehicles / 15 min"),
    ("tl", "Air temperature", "Degrees Celsius"),
    (f"past_{oldest_lag}m_east_right_green_s", f"East-right green, lag {oldest_lag} min", "Seconds / 15 min"),
]
fig, axes = plt.subplots(2, 3, figsize=(12, 6))
for column_index, (field, title, unit) in enumerate(scale_examples):
    axes[0, column_index].hist(X_train_unscaled[field], bins=35, color="#567eae", edgecolor="white", linewidth=0.3)
    axes[1, column_index].hist(X_train_scaled[field], bins=35, color="#16877b", edgecolor="white", linewidth=0.3)
    axes[0, column_index].set(title=title, xlabel=unit)
    axes[1, column_index].set(xlabel="Standard deviations from training mean")
    axes[1, column_index].axvline(0, color="#303b47", linestyle="--", linewidth=1)
axes[0, 0].set_ylabel("Training origins (unscaled)")
axes[1, 0].set_ylabel("Training origins (standardized)")
fig.suptitle(f"StandardScaler fitted on training only ({len(pieces['train']):,} origins)", weight="bold")
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.text(0.5, 0.01, "Scale changes; distribution shape and real peaks are preserved. No validation/test fitting.",
         ha="center", fontsize=9, color="#536171")
show_processing_figure(fig, "04_training_scaling_comparison.png")

# %% [markdown]
# ## 7. 验证和测试只转换，不重新拟合
#
# 两个集合复用训练集参数。y 保留原始车辆数；没有目标缩放或目标插补。
# 此处只检查数据尺寸、对齐与有限数值，不训练预测模型。

# %%
transformed = {}
for name, part in pieces.items():
    transformed[name] = transform_inputs(part, bundle, "standardized")
    assert transformed[name].index.equals(targets.loc[part.index].index)
    assert np.isfinite(transformed[name].to_numpy()).all()
display(pd.DataFrame([
    {"split": name, "X_shape": str(frame.shape), "y_shape": str(targets.loc[frame.index].shape)}
    for name, frame in transformed.items()
]))

# %% [markdown]
# ## 8. 导出完整产物
#
# 同一入口也可在命令行执行 `python -m traffic_preprocessing`。
# 输出目录受 Git 忽略规则保护；原始与组员派生数据均保留。
# 这里调用共用导出入口，避免 Notebook 与脚本出现两套规则。

# %%
report = run(CONFIG_PATH)
print("Generated output:", OUTPUT.relative_to(ROOT))
display(pd.DataFrame([
    {"split": name, "rows": count, "model_features": report["model_feature_columns"], "targets": 4}
    for name, count in report["split_rows"].items()
]))
print("New/old origin comparison:", report["window_origin_comparison"])

# %% [markdown]
# ## 9. 重载并验证复现
#
# 用保存的训练期处理器重新转换验证输入，结果应与导出文件一致。
# 后续建模直接读取 X/y；组员 EDA 可读取未缩放的 `cleaned_windows.csv.gz`，
# 并通过 `split_index.csv.gz` 选择训练日期研究规律。

# %%
saved_bundle = joblib.load(OUTPUT / "preprocessor.joblib")
validation_inputs = pd.read_csv(OUTPUT / "inputs_validation.csv.gz", index_col=0, parse_dates=True)
exported = pd.read_csv(OUTPUT / "X_validation_standardized.csv.gz", index_col=0, parse_dates=True)
replayed = transform_inputs(validation_inputs, saved_bundle, "standardized")
assert exported.index.equals(replayed.index)
assert exported.columns.tolist() == replayed.columns.tolist()
np.testing.assert_allclose(exported.to_numpy(), replayed.to_numpy(), rtol=1e-12, atol=1e-12)
print("PASS: saved processor reproduces the exported validation matrix.")
print("Preprocessing completed. EDA and forecasting models are separate next steps.")

# %% [markdown]
# ### 9.1 分开记录技术检查与实时验收
#
# 车辆代理检查通过、按假设天气时间连接通过、处理器复现通过，各自有明确检查范围。
# 它们不能替代整套实时输入的可用性验收。当前 `transform_inputs` 接收已汇总业务输入，
# 没有逐特征实际发布时间，也没有实现逐项 `available_at <= origin` 的运行时校验。
# 下面如实导出“已通过”和“尚未验证”的状态；未验证不能标成通过。

# %%
timing_acceptance = {
    "data_profile": "offline_buffered_history",
    "observation_buffer_minutes": buffer_minutes,
    "vehicle_audits": [original_latest, original_four, buffered_same_origins, current_timing],
    "checks": [
        {"check": "archived_counted_vehicle_completion", "status": "passed",
         "scope": "All four history buckets at retained buffered origins; recorded track-end proxy only"},
        {"check": "weather_assumed_release_alignment", "status": "passed",
         "scope": "Archive timestamps with an assumed 60-minute publication buffer; checked in load_sources"},
        {"check": "saved_processor_reproduction", "status": "passed",
         "scope": "Reloaded processor matches exported validation inputs"},
        {"check": "pedestrian_actual_availability", "status": "not_verified",
         "scope": "No per-track completion or actual release timestamps in packaged pedestrian data"},
        {"check": "weather_actual_publication_and_revision", "status": "not_verified",
         "scope": "Assumed release time is not a historical publication log"},
        {"check": "signal_actual_availability", "status": "not_verified",
         "scope": "Archived interval inference and coverage checks do not prove online availability"},
        {"check": "archive_selection_online_equivalence", "status": "not_verified",
         "scope": "Retrospective source classification, filtering and target-coverage selection remain offline"},
        {"check": "runtime_per_feature_available_at_guard", "status": "not_implemented",
         "scope": "transform_inputs accepts pre-aggregated inputs without actual per-feature release timestamps"},
    ],
    "full_real_time_acceptance": "not_passed_pending_availability_evidence",
    "interpretation": "Vehicle proxy passes; this is not evidence that a trained model leaked, nor a live-system certificate.",
}
audit_path = ROOT / "group_a/notebooks/offline_baseline/preprocessing_timing_audit.json"
audit_path.write_text(json.dumps(timing_acceptance, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
display(pd.DataFrame(timing_acceptance["checks"]))
display(Markdown(
    "**验收结论：车辆完成时间代理与离线处理检查通过；完整实时输入可用性尚未通过验收。** "
    "后续应选择继续明确作为离线延迟方案，或补齐实际可用时间与运行时校验后再验收实时版本。"
))
print("Saved timing audit:", audit_path.relative_to(ROOT))

# %% [markdown]
# ## 本阶段交付
#
# `cleaned_windows.csv.gz`：保留原单位的历史输入和四目标；
# `inputs_*.csv.gz`：模型处理前的输入；`X_*_unscaled.csv.gz`、`X_*_standardized.csv.gz`：两种模型输入；
# `y_*.csv.gz`：四目标；`split_index.csv.gz`：时间划分；`sample_audit.csv.gz`：保留/剔除原因；
# `preprocessor.joblib`：训练期拟合的处理器；`feature_schema.json`、`quality_report.json`、`manifest.json`：字段、质量与追溯。
#
# 四张处理诊断图嵌入本 Notebook，并保存在 `group_a/notebooks/offline_baseline/figures/`，供报告复用。
#
# **验收边界**：本次通过离线、带延迟历史的预处理与车辆完成时间检查；
# 行人最终类别、天气实际发布时间、灯态回溯处理和发布筛选的在线可用性尚未充分证明。
# 当前输入不代表完整上游需求或真实排队长度，也不证明已能实时迁移到虚构繁忙路口。
# 接入时须按相同观测区域、车辆口径、时间缓冲和字段字典提供输入，逐类检查实际可用时刻。
#
# **对照交接**：本版 `data/preprocessed/sitpet_v1_1/` 的固定 split 和 X/y 用于缓冲版离线实验；
# 原版 `data/processed/sitpet_v1_1/` 用于来源核对与对照，组员的原版 EDA 图不自动变成本版训练期结论。
# 新主线采用A3已确认车辆历史和日历；其完整半年as-of训练表尚未生成，不能直接沿用本版147列作为主模型输入。
# 后续在训练期研究趋势、波动等新特征，在固定验证集比较模型与预处理效果，方案冻结后再做最终测试。
# 本 Notebook 的诊断图与测试不代替预测模型的 MAE/RMSE/R² 评价。
