# %% [markdown]
# # SIT-PET：复用半年 A3 数据与预处理交接
# 本Notebook复用组员已发布的10722行训练表，补充时间覆盖检查、严格接口与处理器复现。
# 不隐式下载或重建半年轨迹，不训练预测模型，不替代组员EDA。

# %%
from pathlib import Path
import sys
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "traffic_preprocessing").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from traffic_preprocessing.asof.common import COUNTS, TARGETS, read_json
from traffic_preprocessing.asof.handoff import DATA, OUTPUT, load_verified_handoff, read_frame, verify_training_package
from traffic_preprocessing.asof_pipeline import frozen_solution, load_grid, query_history_asof, transform_main

if not (OUTPUT / "manifest.json").exists():
    verify_training_package(audit_local=False)
report, bundle = load_verified_handoff()
schema = read_json(DATA / "feature_schema.json")
figures = ROOT / "group_a/notebooks/preprocessing/figures"
figures.mkdir(parents=True, exist_ok=True)
display(pd.Series({k: report[k] for k in ("upstream_revision", "retained_rows", "split_rows", "business_input_columns", "model_feature_columns")}))

# %% [markdown]
# ## 1. 共用数据与固定划分
# 数据来自7c2ef56：训练7031行、验证1851行、测试1840行。21列业务输入编码为27列。
# 1—4月训练、5月验证、6月测试；完整历史和未来15分钟目标均在所属集合内。
# 五月参与规则选择，六月一日及半年来源EDA已有接触，六月不能称完全未见盲测。

# %%
solution = frozen_solution()
grid = load_grid(solution)
inputs, targets, matrices = {}, {}, {}
for split, (start, end) in solution["splits"].items():
    inputs[split] = read_frame(OUTPUT / f"inputs_{split}.csv.gz")
    targets[split] = read_frame(DATA / f"y_{split}.csv.gz")
    matrices[split] = read_frame(DATA / f"X_{split}_unscaled.csv.gz")
    index = inputs[split].index
    assert index.equals(targets[split].index)
    assert list(targets[split].columns) == TARGETS
    assert (index-pd.Timedelta(hours=1) >= pd.Timestamp(start)).all()
    assert (index+pd.Timedelta(minutes=15) <= pd.Timestamp(end)).all()
    np.testing.assert_array_equal(targets[split], grid.loc[index, TARGETS])
display(pd.DataFrame({name: {"rows": len(frame), "start": frame.index.min(), "end": frame.index.max(), "raw_features": frame.shape[1]} for name, frame in inputs.items()}).T)

# %% [markdown]
# ## 2. 时间契约
# A3连续三个稳定vehicle点确认，间隔≤500ms。按event_time归桶、按available_at≤起点使用。
# 回放的200ms处理延迟是假设。完整轨迹参考类别只用于事后标签与审计。

# %%
fig, ax = plt.subplots(figsize=(10, 2.8))
for i, start in enumerate((-60, -45, -30, -15)):
    ax.broken_barh([(start, 15)], (.25, .45), facecolors=["#387f91", "#4796a2", "#69aeb2", "#99c7c2"][i], edgecolor="white")
    ax.text(start+7.5, .475, f"lag {-start}m", ha="center", va="center")
ax.broken_barh([(0, 15)], (.25, .45), facecolors="#d99758")
ax.text(7.5, .475, "future y", ha="center", va="center")
ax.axvline(0, color="#172f3a", linewidth=2)
ax.text(-12, .85, "origin t: only available_at <= t", ha="center")
ax.set(xlim=(-65, 20), ylim=(0, 1.1), xlabel="Minutes relative to prediction origin", yticks=[])
ax.spines[["left", "right", "top"]].set_visible(False)
fig.tight_layout(); fig.savefig(figures / "01_asof_timeline.png", dpi=150)
plt.show()

# %% [markdown]
# ## 3. 迟确认不回填：合成边界案例
# 下例事件在起点前100ms入区、起点后100ms才确认、再加200ms后才可用。
# 第一个起点不能使用它；15分钟后的起点可在原桶使用它，不移动事件所属桶。

# %%
t = int(pd.Timestamp("2025-01-02T01:00:00Z").timestamp()*1000)
events = pd.DataFrame({"object_id": [1], "arm": ["north"], "event_time_ms": [t-100],
                       "confirmed_at_ms": [t+100], "available_at_ms": [t+300]})
cycles = np.arange(t-3600100, t+900001, 100, dtype=np.int64)
origins = pd.to_datetime([t, t+900000], unit="ms", utc=True)
counts, timing = query_history_asof(events, cycles, origins)
assert counts.iloc[0].past_15m_north_confirmed == 0
assert counts.iloc[1].past_30m_north_confirmed == 1
assert counts.iloc[1].past_15m_north_confirmed == 0
assert (timing.max_available_at_ms_used <= origins.as_unit("ms").asi8).all()
display(counts[["past_30m_north_confirmed", "past_15m_north_confirmed"]])
display(timing[["history_proxy_eligible_at_t", "max_available_at_ms_used"]])

# %% [markdown]
# ## 4. 缺测与观测零值
# query_history_asof不接收目标或事后valid_target。覆盖也仅使用起点已模拟收到的周期。
# 缺观测保留NA；合格代理覆盖下无确认事件才是观测零值。周期不是实际采集心跳。

# %%
missing, health = query_history_asof(events, np.array([], dtype=np.int64), origins[:1])
assert missing.isna().all().all()
assert not health.iloc[0].history_proxy_eligible_at_t
display(health[["history_proxy_eligible_at_t", "history_reason"]])

# %% [markdown]
# ## 5. 全包验收与本地覆盖核验边界
# 发布表10722行已验证标签、成员和处理器复现；历史覆盖仍是事后档案口径。
# 本地周期缓存只能验证其中一部分起点，其余必须标为未核验，不能写成全半年实时健康通过。

# %%
display(pd.Series(report["local_asof_coverage_audit"]))
assert report["target_mismatches"] == 0
assert report["archived_membership_reproduced"]
assert report["train_only_scaling_reproduced_all_splits"]
assert not report["actual_live_reception_verified"]
monthly = pd.DataFrame(index=pd.Index(sorted(set(grid.index.strftime("%Y-%m"))), name="UTC month"))
monthly["full_grid"] = pd.Series(grid.index.strftime("%Y-%m")).value_counts().reindex(monthly.index)
published_index = pd.concat(matrices.values()).index
monthly["published_archive"] = pd.Series(published_index.strftime("%Y-%m")).value_counts().reindex(monthly.index, fill_value=0)
coverage_file = OUTPUT / "available_cache_coverage_audit.csv.gz"
if report["local_asof_coverage_audit"].get("performed") and coverage_file.exists():
    checked = read_frame(coverage_file)
    monthly["local_asof_checked"] = pd.Series(checked.index.strftime("%Y-%m")).value_counts().reindex(monthly.index, fill_value=0)
display(monthly)
ax = monthly.plot.bar(figsize=(10, 4), color=["#cfdbdd", "#387f91", "#d99758"])
ax.set(ylabel="Prediction origins", title="Published data and locally assessed coverage")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
ax.figure.tight_layout(); ax.figure.savefig(figures / "02_verification_coverage.png", dpi=150)
plt.show()

# %% [markdown]
# ## 6. 仅训练期拟合的处理器
# 为保持与组员文件一致，16个计数和2个时刻周期编码都沿用训练期StandardScaler。
# 星期one-hot、周末、假日不缩放。不插补必需计数，不修改目标，不裁剪高峰。

# %%
numeric = bundle["continuous_columns"]
display(pd.DataFrame({"mean": bundle["scaler"].mean_, "scale": bundle["scaler"].scale_}, index=numeric))
for split, raw in inputs.items():
    for standardized in (False, True):
        variant = "standardized" if standardized else "unscaled"
        expected = read_frame(DATA / f"X_{split}_{variant}.csv.gz")
        actual = transform_main(raw, bundle, standardized)
        assert list(actual.columns) == schema["selected_columns"]
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
print("All six published X matrices reproduced from the train-fitted saved processor.")

# %% [markdown]
# ## 7. 严格接口
# 处理器只接收21列业务输入及固定顺序。额外标签、质量列、旧147列、缺失计数和错误日历均拒绝。
# 已编码的27列X可直接交给模型，不要再次送进业务输入处理器。

# %%
bad = inputs["validation"].head(2).assign(future_target=999)
try:
    transform_main(bad, bundle)
except ValueError as error:
    print("Expected rejection:", error)
else:
    raise AssertionError("Extra target field was accepted")
print("Raw inputs:", len(bundle["raw_columns"]), "Model features:", len(bundle["selected_columns"]))

# %% [markdown]
# ## 建模交接
# ```python
# from pathlib import Path
# import pandas as pd
# data = Path("data/training/sitpet_asof_v1")
# X_train = pd.read_csv(data / "X_train_standardized.csv.gz", index_col=0, parse_dates=True)
# y_train = pd.read_csv(data / "y_train.csv.gz", index_col=0, parse_dates=True)
# assert X_train.index.equals(y_train.index)
# ```
# 树模型可使用unscaled版本。真实接入仍需实际接收日志，公开轨迹的空间筛选影响也未消除。
# 四个标签是最终观测参考首触计数，不是人工真值、完整上游需求或排队长度。
