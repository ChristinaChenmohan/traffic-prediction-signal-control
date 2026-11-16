# %% [markdown]
# # SIT-PET 数据预处理
#
# 本 Notebook 完成：质量核对 → X/y 整理 → 时间划分 → 编码 → 训练集拟合标准化 → 导出。
# EDA 由组员单独完成；这里不做预测模型训练、不增加目标标签、不按统计极值删除繁忙高峰。
#
# **时间定义**：四目标仍为起点后 15 分钟观测车流。原始类别依据完整轨迹确认，
# 所以本版使用 15 分钟观测缓冲：09:00 预测时，历史输入为 07:45—08:45，目标为 09:00—09:15。
# 这是一份带缓冲的任务版本，不能与原表的 08:00—09:00 历史窗口混用。
#
# 在编辑器中选择项目 `.venv-preprocessing` 的 Python 内核，然后按顺序运行所有单元。

# %%
from pathlib import Path
import json
import sys

ROOT = next(
    p for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "configs/preprocessing.json").is_file()
    and (p / "traffic_preprocessing").is_dir()
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn
from IPython.display import display
from traffic_preprocessing.pipeline import (
    TARGETS, load_sources, build_windows, availability_audit,
    encode_cycles, fit_bundle, transform_inputs, source_dictionary, run,
)

CONFIG_PATH = ROOT / "configs/preprocessing.json"
config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
SOURCE = ROOT / config["source_directory"]
OUTPUT = ROOT / config["output_directory"]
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
# 这里比较原窗口与增加一桶缓冲的车辆完成情况。此项是车辆结束时间代理检查；
# 打包行人数据没有同等的逐轨迹完成时间，发布数据的回溯筛选限制仍需在报告中说明。

# %%
availability = availability_audit(tables)
display(pd.DataFrame([
    {"observation_buffer_minutes": buffer,
     "original_candidate_windows": availability["original_candidate_rows"],
     "late_counted_vehicle_windows": availability[f"buffer_{buffer}m_late_counted_track_windows"]}
    for buffer in (0, 15)
]))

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
# ## 本阶段交付
#
# `cleaned_windows.csv.gz`：保留原单位的历史输入和四目标；
# `inputs_*.csv.gz`：模型处理前的输入；`X_*_unscaled.csv.gz`、`X_*_standardized.csv.gz`：两种模型输入；
# `y_*.csv.gz`：四目标；`split_index.csv.gz`：时间划分；`sample_audit.csv.gz`：保留/剔除原因；
# `preprocessor.joblib`：训练期拟合的处理器；`feature_schema.json`、`quality_report.json`、`manifest.json`：字段、质量与追溯。
#
# 行人标签仍为离线全轨迹分类，车辆结束时间检查也只是一项代理。
# 接入虚构路口时要由该路口按相同观测区域、车辆口径和缓冲规则提供输入。
