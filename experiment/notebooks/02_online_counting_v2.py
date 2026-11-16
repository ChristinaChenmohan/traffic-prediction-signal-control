# %% [markdown]
# # 方案 A 第二版实验与最终时间口径
#
# 本 Notebook 查看已执行的原始轨迹实验，比较A3/B5/B10/B20，核对锁定选择和新四月日期复核。
# 如结果尚未生成，先按 `../docs/online_counting_v2.md` 执行下载、旧日期选择与新日期重放。
# 所有参考一致性指标均以完整轨迹离线参考为对照，不是人工真值识别准确率；实际接收延迟仍未知。

# %%
from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "experiment/configs/online_counting_v2.json").is_file())
OUTPUT = ROOT / "experiment/reports/v2"
summary = json.loads((OUTPUT / "v2_summary.json").read_text(encoding="utf-8"))
lock = json.loads((OUTPUT / "selection_lock.json").read_text(encoding="utf-8"))
solution = json.loads((ROOT / "experiment/configs/data_timing_solution.json").read_text(encoding="utf-8"))
assert summary["selected_rule"] == lock["selected_rule"] == solution["vehicle_rule"]["name"]
assert summary["protocol_sha256"] == lock["protocol_sha256"]
assert summary["asof_future_uses"] == 0
assert all(row["reference_mismatch_cells"] == 0 for row in summary["reference_checks"])
print("Selected rule:", summary["selected_rule"])
print("New-date check accepted:", summary["new_date_acceptance"])
print("Raw rows replayed:", f"{summary['raw_rows_read']:,}")
print("Real prefix / future perturbation checks:", summary["real_prefix_and_future_perturbation_checks"])
display(pd.DataFrame(summary["reference_checks"]))

# %% [markdown]
# ## 1. 为什么保留A3
#
# 旧八日数据已经用于第一版，不能再称未见盲测。规则在5月29—30日选择后锁定；4月7—9日和12日是新增原始日期复核，属于既定训练月份，不能用来更改选择。
# 预先固定门槛为参考车辆确认比例≥98%、P95确认延迟≤3秒，在合格候选中最小化合计参考不一致。
# B5更少确认参考非车辆，但旧选择期确认覆盖不足；B10/B20未确认更多参考车辆。
# 下面按百分比展示比例，同时保留误差与未确认绝对数量。持续性MAE不参与规则选择。

# %%
metrics = pd.DataFrame(summary["candidate_metrics"])
columns = ["phase", "rule", "reference_count", "confirmed_not_reference", "reference_not_confirmed",
           "reference_confirmation_fraction", "confirmed_reference_agreement", "disagreement_ratio", "p95_delay_s"]
shown = metrics.loc[metrics.phase.isin(["selection", "new_date_check"]), columns].copy()
for column in ["reference_confirmation_fraction", "confirmed_reference_agreement", "disagreement_ratio"]:
    shown[column + "_percent"] = shown.pop(column) * 100
display(shown.round(3))
display(pd.DataFrame(summary["v1_disagreement_reference_classes"]))

# %% [markdown]
# ## 2. 确认覆盖、参考一致性和延迟的取舍
#
# 更严格的规则提高确认事件的参考一致率，同时可能漏掉更多参考车辆。确认延迟不含额外假设的200ms处理延迟。
# 两个阶段的持续性成绩使用各自的共同起点，不能将不同阶段的分数直接当作同难度样本比较；这些结果也不能代替预测模型的最终测试。

# %%
for name in ["01_confirmation_tradeoff.png", "02_latency_and_persistence.png"]:
    display(Image(filename=str(OUTPUT / "figures" / name)))
predictions = pd.DataFrame(summary["prediction_metrics"])
display(predictions.loc[predictions.arm.eq("overall")].round(4))

# %% [markdown]
# ## 3. 冻结的整体方案与尚待实施部分
#
# 车辆主线使用A3：连续3个稳定车辆点、相邻间隔≤500ms，每ID首次进口事件只提交一次；以event_time归桶、available_at限制输入，不等待完整轨迹结束，不回写旧预测快照。
# 主模型先使用四桶四进口的16个已确认计数与日历。行人、灯态、天气保留为注明可用性假设的离线扩展；旧9546行/147特征缓冲版保留对照。
# 真实接入需记录实际接收/处理时刻与采集健康，不能将模拟available_at或无事件误当作已验证的真实时间/有效零流量。
# 半年主数据还需逐日重建as-of样本；本轮仅完成实验与口径冻结。完整方案见 `../docs/final_data_timing_solution.md`。

# %%
display(Markdown(
    f"**冻结车辆规则：{solution['vehicle_rule']['name']}；新日期复核：{summary['new_date_acceptance']}。** "
    "保留A3是按事先高覆盖门槛作出的选择；B5的参考一致性更高，仍作为研究对照。"
))
display(pd.DataFrame([
    {"item": "Archive vehicle-prefix replay", "status": solution["archive_vehicle_replay_accepted"]},
    {"item": "Actual live reception verified", "status": solution["actual_live_reception_verified"]},
    {"item": "Half-year as-of training dataset built", "status": solution["full_half_year_asof_training_table_built"]},
]))
