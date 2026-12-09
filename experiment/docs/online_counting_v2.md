# 第二版车辆确认实验协议

配置为 `experiment/configs/online_counting_v2.json`。四种候选及选择门槛在新原始日期结果产生前固定；不可在复核后更换门槛再宣称通过。

- 开发：旧数据2025-05-26—28；选择：2025-05-29—30。第一版已经查看过旧八日数据，因此不称这两个集合为未见盲测。
- 新原始日期复核：2025-04-07—09及04-12，另下载04-06和04-11作跨日上下文。总共六个固定源文件约1.475GB，按已有181日来源索引核验大小和SHA256；不下载半年。
- 新日期处于既定训练月份，且来源EDA已覆盖半年；这次复核只验证新规则在另一批原始日期的行为，不代替最终模型留出测试。
- 确认覆盖门槛至少98%的参考车辆、P95确认延迟至多3秒。满足门槛后，最小化与全轨迹参考的不一致加未确认比例；不用持续性MAE选确认规则。
- 完整参考只参与评价，车辆投票和持续时间只用当前及此前观测。实际接收日志缺失，available_at采用观测时间加200ms模拟延迟。
- 同时比较确认不一致、参考车辆未确认、桶计数差、确认延迟、同批起点的持续性基线；检查源参考重建、A3回归一致、前缀与未来扰动不改变当前快照。

## Replay

Follow the [V1 and V2 replay guide](reproduce.md#replay-v1-and-v2) from a prepared workspace. The existing-date phase writes `experiment/work/v2/selection_lock.json` before the April evaluation. See the [published V2 results](../reports/v2/REPORT.md) and the [frozen timing decision](final_data_timing_solution.md).
