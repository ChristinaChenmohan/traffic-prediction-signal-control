# 来源重建与基础审计

这里保存训练包的来源处理工具。常规建模直接使用`data/training/`，完整重建命令见[数据重建](../docs/data_rebuild.md)。

| 目录 | 保留用途 |
| --- | --- |
| `dataset_search_round2/trajectory_evidence/` | 固定ZIP成员索引与最初样本审计；仍被下载器及流量审计引用 |
| `sitpet_week_validation/` | 轨迹/覆盖基础审计、按ZIP范围下载及信号处理 |
| `sitpet_three_months/` | 复用基础审计的半年轨迹下载、计数与天气对齐 |
| `sitpet_full_public/` | 半年历史灯态和行人离线扩展匹配 |

下载器按索引获取原始日分区，聚合脚本复用逐日缓存，半年匹配表用于来源 EDA 与仿真需求。原始大文件和计算缓存保存在本地。[计数规则与验证记录](../../experiment/README.md)
