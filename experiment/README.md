# 车辆计数时间审计实验

这里独立保存两轮实验及补充复核的实现、协议、测试、Notebook、报告、图表及少量审计快照。主工程的批量预处理仍在 `traffic_preprocessing/`，组员 EDA 在 `eda/`。

## 查看结果

- [第一轮报告](reports/v1/REPORT.md)：八日原始轨迹、实时前缀确认与十五分钟缓冲对照。
- [第二轮报告](reports/v2/REPORT.md)：四种确认规则、旧日期锁定选择与新增四月日期复核。
- [3 月七日独立复核](reports/march_validation/REPORT.md)：用冻结的 A3 在另一批训练期日期验证计数可用时间和持续性预测。
- [70 条轨迹的逐案证据抽查](reports/category_audit/REPORT.md)：类别分歧、对照轨迹及带人工复核栏的 AI 辅助判读记录。
- [第二轮已执行Notebook](notebooks/02_online_counting_v2.ipynb)；同目录 `.py` 为分块源码，可按需导出 Markdown。
- [最终整体方案](docs/final_data_timing_solution.md) 与 [冻结配置](configs/data_timing_solution.json)。

实验选定 A3 连续三点确认规则。B5 的确认事件与档案参考更一致，旧日期参考车辆确认率为 97.78%。依据预先设定的 98% 覆盖门槛，A3 入选并通过新增日期复核。半年共用训练包采用该规则，档案回放按 200 毫秒处理延迟计算。[数据交接](../group_a/docs/data_preparation.md)

## 目录

| 路径 | 内容 |
| --- | --- |
| `online_counting*.py` | 两轮计数规则；只用当前及此前观测确认 |
| `run_*.py`、`audit_*.py` | 原始轨迹重放、案例审查与评估入口 |
| `configs/`、`docs/` | 冻结协议和解释 |
| `tests/` | 时间属性与回归测试 |
| `reports/` | 各轮实验和补充复核的报告、结果与证据 |
| `raw/` | 新下载的原始分区；Git忽略 |
| `work/` | 从当前代码重新运行的完整输出；Git忽略 |
| `cache/` | 目录整理前的本地历史输出；Git忽略，不作为当前复跑输入 |

`reports/*/artifact_manifest.json` 逐项校验发布文件。`provenance/full_run_manifest.json` 记录完整运行及当时的事件缓存。原始轨迹按公共来源索引和哈希追溯。

发布副本的Markdown、JSON与普通CSV统一为UTF-8/LF；完整运行回执中的文件哈希描述原始本地输出字节，发布副本请使用本目录自己的清单校验。

## 复现

以下命令从仓库根目录执行，环境为Python3.14.3及已固定依赖。安装依赖后，可直接查看已发布Notebook，无需下载原始轨迹。

```powershell
python -m pip install -r experiment/requirements.txt
python experiment/verify_reports.py
python -m unittest discover -s experiment/tests -v
python -m unittest discover -s group_a/tests -v
```

完整重跑需要约3.2GB的14个原始分区。下载器仅请求协议内的ZIP成员，支持断点；复用已有 `data/raw/sitpet/tracks/` 文件，新文件放 `experiment/raw/`，并核验固定来源SHA256。

```powershell
python experiment/download_sources.py --group all
python experiment/run_online_counting_pilot.py
python experiment/audit_online_counting_samples.py
python experiment/run_online_counting_pilot.py
python experiment/run_online_counting_v2.py --existing-only
python experiment/run_online_counting_v2.py
python experiment/publish_reports.py
python group_a/scripts/build_preprocessing_notebook.py --source experiment/notebooks/02_online_counting_v2.py --execute
```

第二轮在旧日期锁定规则，再用新增日期复核。回放采用 200 毫秒处理延迟，一致率的参照为完整档案轨迹的分类。各轮报告给出覆盖率、确认延迟与误差。
