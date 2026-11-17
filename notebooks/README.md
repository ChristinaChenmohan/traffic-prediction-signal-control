# Notebook 导航

| 模块 | 入口 | 数据口径 |
| --- | --- | --- |
| 主预处理 | [preprocessing/01_asof_preprocessing.ipynb](preprocessing/01_asof_preprocessing.ipynb) | 共用10,722行A3车辆历史与日历，27特征 |
| 旧离线对照 | [offline_baseline/01_buffered_preprocessing.ipynb](offline_baseline/01_buffered_preprocessing.ipynb) | 15分钟缓冲、9,546行、147特征，含离线扩展字段 |
| 规则试验 | [../experiment/notebooks/02_online_counting_v2.ipynb](../experiment/notebooks/02_online_counting_v2.ipynb) | A3/B5/B10/B20冻结选择与新日期复核 |
| 来源EDA | [../eda/eda.ipynb](../eda/eda.ipynb) | 组员完成的半年来源数据EDA |

每份预处理Notebook有三个同步文件：`.py`是唯一编辑源码，`.ipynb`保存执行结果，`_cells.md`提供可复制代码块。图表在各模块的`figures/`。这些是不同交付形式，不维护三套独立实现。

在仓库根目录重建并执行主流程：

```powershell
python scripts/build_preprocessing_notebook.py --execute
```

需要重新执行旧对照时显式指定源码：

```powershell
python scripts/build_preprocessing_notebook.py --source notebooks/offline_baseline/01_buffered_preprocessing.py --execute
```

依赖见`requirements-notebook.txt`。主流程复用已发布训练表，不隐式下载半年轨迹；旧对照会重建自己的本地离线输出。建模主线与覆盖限制见[数据交接](../docs/data_preparation.md)。
