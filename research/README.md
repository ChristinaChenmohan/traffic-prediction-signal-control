# 来源重建与基础审计

这里保存训练包的来源处理工具。常规建模直接使用`data/training/`，完整重建命令见[数据重建](../docs/data_rebuild.md)。

| 目录 | 保留用途 |
| --- | --- |
| `dataset_search_round2/trajectory_evidence/` | 固定ZIP成员索引与最初样本审计；仍被下载器及流量审计引用 |
| `sitpet_week_validation/` | 轨迹/覆盖基础审计、按ZIP范围下载及信号处理 |
| `sitpet_three_months/` | 复用基础审计的半年轨迹下载、计数与天气对齐 |
| `sitpet_full_public/` | 半年历史灯态和行人离线扩展匹配 |

这些目录共同构成来源追溯链，不因名称带有历史研究阶段而删除。大轨迹、逐日缓存与临时输出按`.gitignore`保留本地。规则候选比较及冻结证据统一在`experiment/`。
