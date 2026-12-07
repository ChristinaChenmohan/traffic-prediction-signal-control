# 独立车辆计数实验数据

`raw/` 中有原实验使用的路口围栏与 SIT-PET 来源及许可说明。`processed/` 中有原始轨迹索引和实验使用的历史参考网格。下载器、Notebook 和旧实验环境的辅助文件在 `support/`。

## 核验已发布报告

从仓库根目录运行 `python -m experiment.verify_reports`。这个命令只用 Python 标准库。

## 复跑原实验

原脚本按原有目录结构查找数据。可在 Git 忽略的 `runs/experiment/` 建一个本地工作目录，按下列对应关系复制：

- 仓库根目录的 `experiment/` → `runs/experiment/experiment/`
- `data/experiment_data/raw/` → `runs/experiment/data/raw/`
- `data/experiment_data/processed/` → `runs/experiment/data/processed/`
- `data/experiment_data/support/group_a/` → `runs/experiment/group_a/`

切换到 `runs/experiment/`，用原实验的 Python 3.14.3 环境执行：

```text
python -m pip install -r experiment/requirements.txt
python -m unittest discover -s experiment/tests -v
python -m experiment.download_sources --group all
python -m experiment.run_online_counting_pilot
python -m experiment.run_online_counting_v2 --existing-only
python -m experiment.run_online_counting_v2
```

已有轨迹分区可以先放到工作目录的 `data/raw/sitpet/tracks/`。新下载和计算结果留在工作目录的 `experiment/raw/` 和 `experiment/work/`。 [原始实验记录](../../experiment/README.md)
