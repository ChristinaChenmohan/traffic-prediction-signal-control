# Notebook 导航

| 模块 | 入口 | 数据口径 |
| --- | --- | --- |
| 主预处理 | [preprocessing/01_asof_preprocessing.ipynb](preprocessing/01_asof_preprocessing.ipynb) | 共用10,722行A3车辆历史与日历，27特征 |
| 旧离线对照 | [offline_baseline/01_buffered_preprocessing.ipynb](offline_baseline/01_buffered_preprocessing.ipynb) | 15分钟缓冲、9,546行、147特征，含离线扩展字段 |
| 规则试验 | [../experiment/notebooks/02_online_counting_v2.ipynb](../../experiment/notebooks/02_online_counting_v2.ipynb) | A3/B5/B10/B20冻结选择与新日期复核 |
| 来源EDA | [../eda/eda.ipynb](../eda/eda.ipynb) | 组员完成的半年来源数据EDA |

每份预处理 Notebook 的 `.py` 是分块源码，`.ipynb` 保存执行结果。构建命令加 `--export-cells` 可导出 Markdown。图表保存在各模块的 `figures/`。

在仓库根目录重建并执行主流程：

```powershell
python group_a/scripts/build_preprocessing_notebook.py --execute
```

需要重新执行旧对照时显式指定源码：

```powershell
python group_a/scripts/build_preprocessing_notebook.py --source group_a/notebooks/offline_baseline/01_buffered_preprocessing.py --execute
```

依赖见 `group_a/requirements-notebook.txt`。主流程读取已发布训练表，旧对照用来源表重建本地离线输出。[建模输入与覆盖口径](../docs/data_preparation.md)
