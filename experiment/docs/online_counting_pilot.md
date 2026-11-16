# 方案 A：实时信息计数试验

本地诊断试验，使用已有的 2025-05-25 至 2025-06-01 八个轨迹分区；5 月 25 日用于跨日上下文，比较时段为 UTC 5 月 26 日至 6 月 2 日（右端不含）。保留现有半年正式数据和缓冲版预处理。

## 预先固定的规则

- 只有连续 3 个 `TRACKING` 点为 `vehicle`，且相邻点间隔不超过 500ms 时确认车辆。其他类别、非稳定状态或过长间隔重置连续计数。规则在结果产生前固定，不以本周成绩调参。
- `event_time` 为首次稳定观测进入官方进口区域的时间；`confirmed_at` 为当时及此前信息首次满足确认条件的时间；`available_at = confirmed_at + 200ms`。200ms 仅为模拟处理延迟；另报告 0/200/1000/5000ms 敏感性，没有真实接收日志。
- 每 ID 只记录一次首次进口事件；后续类别不回写过去事件。按 `event_time` 分桶，按 `available_at <= origin` 查询历史快照，绝不按确认时间换桶。
- 全轨迹多数类别只用于独立参考计数与差异诊断，不参与在线确认。它不是人工真值；发布数据的空间筛选和 ID 碎片限制仍存在。
- 原始文件按 object_id/时间排序。计数与类别状态是逐对象独立的，因此分块处理完整对象前缀与全局时间回放等价；持有最后一个 ID 跨块状态，并核验跨文件 ID 唯一性。不得把原文件行顺序直接当作全局时间顺序。

## 评价与验收

1. 合成边界测试与真实轨迹前缀重算：删除或扰动起点后的观测，起点时可见的计数事件必须不变；迟确认不得回填旧快照，跨块/跨日不得重复。
2. 比较确认延迟、跨十五分钟边界确认、与全轨迹参考的类别及进口计数差异；不得称参考一致率为真实识别准确率。
3. 原样本、十五分钟缓冲和方案 A 使用共同覆盖合格的起点比较持续性基线 MAE/RMSE；原档案即时计数只作带未来信息风险的诊断参照。模型未训练，这不是最终测试成绩。
4. 区分档案回放因果检查与真实系统可用性：方案 A 本轮只修复车辆类别等待全轨迹的依赖，不替代行人、灯态、天气发布延迟审查。

## 运行

```powershell
.\.venv-preprocessing\Scripts\python.exe -m unittest discover -s experiment/tests -p test_online_counting.py -v
.\.venv-preprocessing\Scripts\python.exe experiment/run_online_counting_pilot.py
.\.venv-preprocessing\Scripts\python.exe experiment/audit_online_counting_samples.py
.\.venv-preprocessing\Scripts\python.exe experiment/run_online_counting_pilot.py
```

中间事件、逐起点快照、机器可读结果、报告和图表保存到独立的 `experiment/work/v1/`（Git 忽略）。输入源码或协议变化使缓存失效。无需新增下载；当前不扩展半年、不改正式模型特征、运行脚本不自动推送远端。

第二条原始回放命令之后的定向审查会重新读取各文件中的选定轨迹，按模拟接收时间截断，并检查尚未收到的观测不能改变已可见事件。最后一条命令复用事件缓存，将定向审查结果纳入报告。
