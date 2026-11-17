# 旧15分钟缓冲版离线对照

本模块处理仓库现有半年派生表，输出四进口车流预测的标准输入与标签。EDA 由组员独立完成；本模块只做质量检查、时间对齐、划分、编码、缺失策略与缩放，不训练预测模型。

此页描述现有十五分钟缓冲版离线对照。两轮原始轨迹实验后的主线为A3车辆前缀确认与as-of历史，见[最终时间口径方案](../experiment/docs/final_data_timing_solution.md)和[新版半年管道与验收](data_preparation.md)；不能将此页147列输出直接当作新主模型输入。

## 运行

本次实测环境为 Python 3.14.3。首次使用在仓库根目录执行：

```powershell
python -m venv .venv-preprocessing
.\.venv-preprocessing\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv-preprocessing\Scripts\python.exe -m traffic_preprocessing
.\.venv-preprocessing\Scripts\python.exe -m unittest discover -s tests -v
```

已安装好依赖后无需再次安装。Notebook 为 `notebooks/offline_baseline/01_buffered_preprocessing.ipynb`，对应的分单元代码为同目录 `.py`（`# %%` 标记，可在 VS Code 分块运行）。选择 `.venv-preprocessing` 解释器，按顺序运行单元。可用以下命令从分块代码重建并执行 Notebook：

```powershell
.\.venv-preprocessing\Scripts\python.exe scripts/build_preprocessing_notebook.py --source notebooks/offline_baseline/01_buffered_preprocessing.py --execute
```

同目录 `01_buffered_preprocessing_cells.md` 提供相同内容的 Markdown Python 代码块，方便阅读或逐块复制。三种形式由同一分块源码生成；当前含 15 个代码单元。

## Notebook 处理诊断图与时间验收

Notebook 在组员 EDA 之外增加四张处理诊断图，均从实际数据或当前配置生成，嵌入执行输出，并保存到 `notebooks/offline_baseline/figures/`：

| 图 | 解释的问题 |
| --- | --- |
| `01_prediction_timeline.png` | 原版与带缓冲版历史区间如何变化，未来目标区间保持一致 |
| `02_vehicle_timing_audit.png` | 同一批原版起点上的四桶车辆完成时间对比，以及原版最近桶的延迟分布 |
| `03_quality_filter_funnel.png` | 各质量条件按顺序如何改变样本量，不重复累计剔除原因 |
| `04_training_scaling_comparison.png` | 仅训练期的三项输入在标准化前后的尺度变化；不用于宣称模型精度改善 |

原版 EDA 最近桶审计与当前保留缓冲样本的四桶审计分别报告，避免把不同分母混为同一实验。时间单位显式统一为毫秒；缺少历史或非空桶完成时间时单独报告，不能当作通过。

Notebook 同时导出 `notebooks/offline_baseline/preprocessing_timing_audit.json`，分开记录已通过的车辆完成时间代理、假设天气连接及处理器复现检查，与尚未验证的行人、天气、灯态实际可用时间和发布筛选限制。当前 `transform_inputs` 接收已汇总输入，没有逐特征实际发布时间及相应运行时校验。因此，当前可交付离线带缓冲版本，完整实时输入可用性尚未通过验收；不能用“零晚结束车辆窗口”替代这一验收。

## 本次运行结果

带缓冲版本共 9,546 行：训练 6,399、验证 1,828、测试 1,319；139 个业务输入列经过时间/风向周期编码、星期 one-hot 等处理，得到 147 个模型输入，另有四个原单位标签。业务输入没有缺失，本次没有实际填补。未发现需删除的训练常量或完全重复模型列，因此保持 147 列，供组员 EDA 后再讨论相关性筛选。

原 9,623 个起点与新起点有 9,308 个共有；315 个仅原版存在，238 个仅缓冲版存在。提供 `sample_audit.csv.gz` 中 `was_original_candidate` 与 `retained` 两列用于交接。EDA 图若基于原版仍可用于解释来源，但建模对照需统一使用此版本的起点清单，不能只按总行数相减理解数据变化。

## 数据口径与时间修正

四个 y 仍是起点之后 15 分钟各进口的观测 `vehicle` 轨迹首次触达数，保持非负整数，既不插补也不缩放。

现有表使用完整轨迹确认车辆类别。对 9,623 个原候选窗口检查，9,592 个的最近历史桶有已计车辆在起点后结束。本版默认增加 15 分钟观测缓冲，并按完整网格重建历史：

- 在 09:00 预测，历史桶为 07:45—08:00、08:00—08:15、08:15—08:30、08:30—08:45。
- 目标为 09:00—09:15；缓冲间隔为 08:45—09:00。
- 历史列前缀相应为 `past_75m_`、`past_60m_`、`past_45m_`、`past_30m_`。
- 该版本与组员原始 60/45/30/15 分钟输入不混用，四目标定义不变。

已计车辆的历史轨迹结束时间必须不晚于预测起点。此检查只是部分可用性依据：行人没有同等逐轨迹完成时间，源数据仍经过回溯类别判断和发布筛选。输入代表固定观测区域的轨迹计数，不是完整上游需求；接入虚构路口时需保持同一观测口径。

## 处理内容

1. 校验来源清单、时间网格、计数、灯态 900 秒守恒、天气可用时间和原候选窗口对应关系。
2. 仅对完全重复行去重；同一起点内容冲突则报错。目标缺测保留来源 NA 并不纳入训练，完整历史、灯态与行人覆盖不足时标记剔除原因。
3. 保留真实高峰，无 IQR/分位数裁剪。当前保留数据没有业务输入缺失；中位数填补器只在训练集拟合，供允许缺失的输入场景复用，必要历史计数缺失会被拒绝。
4. 1—4 月训练、5 月验证、6 月测试；历史与目标区间须完整位于相应分区。
5. 时间/风向用 sin/cos，星期 one-hot，周末/假日/静风标志保留数值。
6. 连续输入用训练期 StandardScaler。只根据训练集检查常量和完全重复特征；没有则不强行删列。标签、来源、时间键和质量标志不会被当作模型业务特征。

## 输出与交接

输出位于 `data/preprocessed/sitpet_v1_1/`，此目录与虚拟环境已加入忽略规则。源数据不覆盖。

| 文件 | 用途 |
| --- | --- |
| `cleaned_windows.csv.gz` | 原单位的完整筛选样本，含历史业务输入与四目标 |
| `inputs_train/validation/test.csv.gz` | 模型处理前的输入，按起点分区 |
| `X_<split>_unscaled.csv.gz` | 已编码、未缩放，方便树模型或缩放对照 |
| `X_<split>_standardized.csv.gz` | 已编码并标准化，方便线性/KNN 等模型 |
| `y_<split>.csv.gz` | 四列原单位标签 |
| `split_index.csv.gz` | 样本所属集合、历史起止和目标结束时间 |
| `sample_audit.csv.gz` | 完整网格各质量条件、保留状态与剔除原因 |
| `preprocessor.joblib` | 仅训练集拟合的两个变换版本 |
| `source_column_dictionary.json` | 原 215 列的角色分类与单位 |
| `feature_schema.json` | 输入、输出、被删特征与分组 |
| `numeric_transform_parameters.json` | 训练中位数、均值、方差和缩放系数 |
| `quality_report.json` / `PREPROCESSING_REPORT.md` | 质量检查、样本漏斗和处理结果 |
| `manifest.json` | 输出文件哈希、配置/实现/来源哈希和环境版本 |

同一 split 的 inputs、X、y 均以 `origin_timestamp_utc` 为索引并保持相同顺序。以下代码可直接交给建模成员：

```python
from pathlib import Path
import pandas as pd

data = Path("data/preprocessed/sitpet_v1_1")
X_train = pd.read_csv(data / "X_train_standardized.csv.gz", index_col=0, parse_dates=True)
y_train = pd.read_csv(data / "y_train.csv.gz", index_col=0, parse_dates=True)
assert X_train.index.equals(y_train.index)
```

复用处理器时，从保存的 schema 提供相同列和带时区起点索引，不把已标准化的 X 再送进去：

```python
from traffic_preprocessing import load_bundle, transform_inputs

bundle = load_bundle(data / "preprocessor.joblib")
raw_inputs = pd.read_csv(data / "inputs_validation.csv.gz", index_col=0, parse_dates=True)
X_validation = transform_inputs(raw_inputs, bundle, variant="standardized")
```

组员做 EDA 时可使用原半年网格与未缩放的清洗表，并通过 `split_index.csv.gz` 明确训练日期。Notebook 和脚本不会发送消息、修改他们的 EDA 文件，或替他们选择基于目标相关性的特征。
