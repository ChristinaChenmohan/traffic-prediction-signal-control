# 第二版车辆确认实验协议

配置为 `experiment/configs/online_counting_v2.json`。四种候选及选择门槛在新原始日期结果产生前固定；不可在复核后更换门槛再宣称通过。

- 开发：旧数据2025-05-26—28；选择：2025-05-29—30。第一版已经查看过旧八日数据，因此不称这两个集合为未见盲测。
- 新原始日期复核：2025-04-07—09及04-12，另下载04-06和04-11作跨日上下文。总共六个固定源文件约1.475GB，按已有181日来源索引核验大小和SHA256；不下载半年。
- 新日期处于既定训练月份，且来源EDA已覆盖半年；这次复核只验证新规则在另一批原始日期的行为，不代替最终模型留出测试。
- 确认覆盖门槛至少98%的参考车辆、P95确认延迟至多3秒。满足门槛后，最小化与全轨迹参考的不一致加未确认比例；不用持续性MAE选确认规则。
- 完整参考只参与评价，车辆投票和持续时间只用当前及此前观测。实际接收日志缺失，available_at采用观测时间加200ms模拟延迟。
- 同时比较确认不一致、参考车辆未确认、桶计数差、确认延迟、同批起点的持续性基线；检查源参考重建、A3回归一致、前缀与未来扰动不改变当前快照。

运行：

```powershell
.\.venv-preprocessing\Scripts\python.exe experiment/download_sources.py --group v2
.\.venv-preprocessing\Scripts\python.exe experiment/run_online_counting_v2.py --existing-only
# 上一步生成selection_lock.json；只有锁定后才处理和评价新日期。
.\.venv-preprocessing\Scripts\python.exe experiment/run_online_counting_v2.py
.\.venv-preprocessing\Scripts\python.exe -m unittest discover -s group_a/tests -v
.\.venv-preprocessing\Scripts\python.exe -m unittest discover -s experiment/tests -v
```

原始新增文件在忽略目录 `experiment/raw/`，实验结果在 `experiment/work/v2/`，第一版保留。正式半年表、组员EDA和现有缓冲版不会被覆盖。新日期复核已经完成，整体方案见 `experiment/docs/final_data_timing_solution.md`。
