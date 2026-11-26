# A3 数据复用、时间覆盖检查与 Notebook 交接

2026-11-17核对组员的三个新提交后，主线改为复用`7c2ef56`的半年训练包，补齐接口、覆盖检查与可执行Notebook。完整原始轨迹、已校验事件/观测周期缓存按需保留在Git忽略目录，不再维护重复的半年构建管道。旧9546行/147特征缓冲版继续单独保留。

## 共用数据与核验结果

直接使用`data/training/sitpet_asof_v1/`的六个X文件、三个y文件及字段清单。共有10722行：训练7031、验证1851、测试1840；21个业务输入编码为27个模型输入。四个标签及方向顺序保持东、西、南、北。组员的半年原始重建、3月复核和70条轨迹抽查见[原重建说明](data_rebuild.md)，不再实现第二套主构建流程。

本地复核全部发布矩阵：标签与来源表一致，X/y索引及分区边界正确；10722个起点的离线筛选成员完全复现；仅用训练集重建的处理器可复现训练、验证、测试的两种X。标准化沿用组员版本，对16个车辆计数及2个时刻周期编码拟合，其他编码不缩放。不能混用原本地原型的列顺序或仅缩放16列的处理器。

```powershell
.\.venv-preprocessing\Scripts\python.exe -m traffic_preprocessing.asof --stage verify
.\.venv-preprocessing\Scripts\python.exe group_a/scripts/build_preprocessing_notebook.py --source group_a/notebooks/preprocessing/01_asof_preprocessing.py --execute
```

以上不下载或重建半年原始轨迹。没有本地回放缓存时仍能校验公开训练包、重建处理器；报告会如实记录未执行缓存覆盖核验。`--skip-local-cache-audit`可显式跳过该可选核验。

输出位于`data/preprocessed/sitpet_asof_handoff_v1/`：保存重建的`preprocessor.joblib`、21列`inputs_<split>.csv.gz`、字段清单、源文件哈希、交接报告与清单；不替换组员发布的X/y，也不占用原半年完整事件输出目录。只有清单的`complete`与`verification_passed`均为true且源文件/实现哈希未变，才可加载已验收交接。

## 两种覆盖口径必须区分

组员的`query_history(grid, events, offsets)`保留既有10722行离线数据口径：事件按available_at限制，历史覆盖沿用事后`valid_target`。它没有因此成为真实采集健康判定。

新增`query_history_asof(events, cycles, origins)`不接受目标或事后覆盖标记。它按首次入区时间归桶，只计available_at≤起点的确认事件；覆盖查询也仅使用timestamp+200ms≤起点的已模拟接收观测。历史桶内必须有观测、左边界有此前上下文，不能与已知>1秒间隔相交；没有已收到观测包围右边界时，末次观测距边界不得超过1秒。失败保留NA与原因，无事件但代理覆盖合格才记观测零值。

200ms是模拟延迟。cycles来自已发布对象的占用观测时间，不是传感器心跳；原始发布的空间筛选无法撤销。可用时间未知、非整数时间、重复ID、无时区/非15分钟网格起点均会拒绝。迟确认只能影响后续起点，不移动原桶或回写旧快照。

截至本次交接，92个已校验缓存支持5130个已发布起点的独立查询，共82080个历史计数全部一致，没有起点被额外覆盖检查拒绝。另5592个发布起点缺少本地周期缓存，标为未核验；不把这一子集结果写成全半年as-of覆盖已通过。补齐剩余周期缓存或真实接收日志后可扩展核验，无需更改A3规则。

## 严格接口与读取示例

`fit_main_processor`只允许冻结训练月份中历史、目标区间完整的输入。`transform_main`要求准确的21列业务字段及顺序，检查时区、15分钟网格、重复起点、非负整数计数、当地日历与缺失值；拒绝额外标签/质量字段、旧147列或已编码27列。验证/测试变换不会重新拟合。

```python
from pathlib import Path
import pandas as pd
from traffic_preprocessing.asof.handoff import load_verified_handoff, read_frame
from traffic_preprocessing.asof_pipeline import transform_main

data = Path("data/training/sitpet_asof_v1")
X_train = pd.read_csv(data / "X_train_standardized.csv.gz", index_col=0, parse_dates=True)
y_train = pd.read_csv(data / "y_train.csv.gz", index_col=0, parse_dates=True)
assert X_train.index.equals(y_train.index)
report, bundle = load_verified_handoff()
raw = read_frame(Path("data/preprocessed/sitpet_asof_handoff_v1/inputs_validation.csv.gz"))
X_validation = transform_main(raw, bundle)
```

Notebook 保留已执行的 `.ipynb` 和分块 `.py` 源码；加 `--export-cells` 可生成 Markdown。内容为共用数据核验、时间示意、迟确认/缺测案例、固定划分、训练期处理器与复现检查，不训练预测模型、不替代组员EDA。

五月参与规则选择、六月一日及半年来源EDA已被查看，六月是时间留出而非完全未接触盲测。完整轨迹参考不是人工真值，输入/标签口径有测量差异；不按最终类别回写历史。真实接收、完整上游需求和控制效果不在本次交接验收范围内。
