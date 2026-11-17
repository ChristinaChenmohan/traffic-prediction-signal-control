# 预处理模块

| 入口或模块 | 职责 |
| --- | --- |
| `python -m traffic_preprocessing.asof --stage verify` | 当前主入口：验证共用训练包、重建处理器、追加已有缓存的覆盖核验 |
| `asof/history.py` | 截至预测起点的事件计数与占用周期覆盖代理；不消费未来标签或事后覆盖标记 |
| `asof/handoff.py` | 发布矩阵核验、21列业务输入恢复、处理器保存与完整性检查 |
| `asof_pipeline.py` | 组员的半年A3训练表构建、编码与变换；保留原有公开接口 |
| `a3_events.py` | 有原始分区时按冻结规则提取、缓存半年事件 |
| `pipeline.py`、`python -m traffic_preprocessing` | 旧15分钟缓冲版离线对照，输出147特征 |

主业务接口为`asof_pipeline.query_history_asof`、`fit_main_processor`、`transform_main`；验收后的本地处理器通过`asof.handoff.load_verified_handoff`加载。旧`query_history`保留事后档案覆盖口径，以复现已发布10722行数据。

算法规则继续复用`experiment/online_counting.py`中已被两轮试验证实的A3实现，不再复制第二套确认规则。输入字段、运行命令和限制见[主说明](../docs/data_preparation.md)。
