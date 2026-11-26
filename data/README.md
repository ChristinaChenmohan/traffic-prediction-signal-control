# 数据目录

| 目录 | 角色 | 是否进入Git |
| --- | --- | --- |
| [`training/sitpet_asof_v1/`](training/sitpet_asof_v1/README.md) | 共用模型 X/y，10,722 行、27 个基线特征；另提供按预测时刻对齐的 16 项行人特征和 6 项天气特征 | 是 |
| [`processed/sitpet_v1_1/`](processed/sitpet_v1_1/README.md) | 完整17,376桶来源网格、质量标记及灯态/行人/天气离线扩展 | 是 |
| [`raw/`](raw/README.md) | 来源、围栏、许可、信号和天气基础资料；下载的完整轨迹另行忽略 | 按现有清单与LFS规则 |
| `preprocessed/sitpet_asof_handoff_v1/` | 共用训练包的本地验收、重建处理器和21列业务输入 | 否，可重新生成 |
| `preprocessed/sitpet_v1_1/` | 旧缓冲版147特征离线输出 | 否，可重新生成 |
| `preprocessed/.sitpet_asof_cache_v1/` | 已完成的原始回放事件、观测周期及其来源回执 | 否，大文件缓存 |

建模读取 `training/`。加入行人或天气特征时，分别使用训练包里的 `X_<split>_pedestrian.csv.gz` 和 `X_<split>_weather.csv.gz`。追溯来源读取 `processed/` 与 `raw/`。插补、缩放、字段筛选只能在训练期学习。原始数据与冻结训练包不覆盖；派生核验输出由[主交接命令](../group_a/docs/data_preparation.md)生成。
