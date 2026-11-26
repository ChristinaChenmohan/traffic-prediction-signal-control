# A 组 · 数据、预处理与来源核验

建模使用萨尔茨堡 SIT-PET 的四进口观测车流。每个预测时刻取过去一小时四段车流与当地日历，编码成 27 列，用于预测随后 15 分钟的四个进口计数。UTC 划分为 1–4 月训练 7,031 行、5 月验证 1,851 行、6 月测试 1,840 行。[共享数据包与字段说明](../data/training/sitpet_asof_v1/README.md)

| 工作 | 入口 |
|---|---|
| 建模数据、对齐的行人和天气扩展 | [共享数据目录](../data/README.md) |
| 来源数据探索与图表 | [EDA Notebook](eda/eda.ipynb) |
| 车辆事件确认、训练期变换和可用时刻 | [预处理实现](../traffic_preprocessing/README.md) · [数据交接](docs/data_preparation.md) |
| 原始轨迹、信号、天气及来源重建 | [来源工具](research/README.md) · [重建说明](docs/data_rebuild.md) |
| A3 三点确认规则的选择与复核 | [规则实验和原始证据](../experiment/README.md) |
| 课堂 Notebook 与离线对照 | [Notebook 导航](notebooks/README.md) · [旧缓冲版口径](docs/offline_baseline.md) |

## 本地复核

在仓库根目录使用 A 组环境。B 组预测模型的依赖版本见 [B 组说明](../group_b/README.md)。

```powershell
python -m pip install -r group_a/requirements.txt
python -m traffic_preprocessing.asof --stage verify
python group_a/scripts/package_sitpet.py --verify --extensions
python experiment/verify_reports.py
```

从原始日轨迹和气象站小时观测重建扩展特征时，运行 `python group_a/scripts/rebuild_extensions.py --raw-dir RAW --output OUT`。输入为 181 个原始分区和已发布主输入的预测时刻，输出为训练、验证、测试各一张行人表和一张天气表。复核单日可追加 `--date 2025-04-08`。[原始数据下载](../data/raw/README.md) · [字段与可用时刻](../data/training/sitpet_asof_v1/README.md)

运行 A 组回归时，先生成旧缓冲版测试所需的本地派生表，再运行两套测试。

```powershell
python -m traffic_preprocessing
python -m unittest discover -s group_a/tests -v
python -m unittest discover -s experiment/tests -v
```

来源 EDA 的 9,623 个多来源窗口、旧缓冲版的 9,546 个窗口和正式模型的 10,722 个窗口各有自己的筛选口径。行人和天气扩展各自与主表逐时刻对齐。B 组用 3、4 月比较了加入行人特征的影响，最终车流模型采用车辆历史与日历。[行人特征对照](../group_b/results/pedestrian_asof_ablation/metrics.csv)
