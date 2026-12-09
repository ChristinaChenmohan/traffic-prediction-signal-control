# 历史实验：预测时刻的数据可用性

本目录已精简，只保留对**当前 12 类转向车流预测**仍有帮助的两个时间原则，以及一份历史示例与可运行测试。其他旧版 A3/B5/B10/B20 选型、MAE 对比、类别抽查、完整回放脚本与图表已从当前分支移除；如需追溯，可从 [精简前的固定提交](https://github.com/ChristinaChenmohan/traffic-prediction-signal-control/blob/eefec423152c4830229c9b6fc966108018978a9d/experiment/README.md) 查看。

## 只保留两条原则

1. **预测不能使用预测时刻以后才获得的信息。** 生成历史特征时，要检查每条记录在预测起点 `t` 是否已经可用：`available_at <= t`。未来才确认的车辆/转向不能倒填之前生成的输入。
2. **事件发生时间和信息可用时间分开。** `event_time`（首次入区）决定统计属于哪个 15 分钟窗口；`confirmed_at`（足够证据首次确认）和 `available_at`（确认后可读取）决定某次预测能否使用它。晚确认不意味着换一个统计窗口。

详细解释、边界例子及新版适用范围见 [时间口径说明](docs/time_rules.md)。历史实测回放的时间一致性检查汇总见 [简化证据](reports/time_evidence.json)。

## 当前保留文件

- `online_counting.py`：**旧 A3 车辆首入区**的独立历史示例，不是新版转向识别的生产算法。
- `tests/test_online_counting.py`：合成轨迹测试，覆盖延迟确认、不回填旧快照、未来观察变化不影响既有结果、时间间隔重置和首次入区去重。
- `docs/time_rules.md`：两条原则及与现行代码的关系。
- `reports/time_evidence.json`：精简前 V1/V2/3 月回放报告中的时间审计结果摘要，附原始版本路径；**不是**重新运行的检查。

## 测试

在仓库根目录、安装 `requirements.txt` 所列的 Python 依赖后运行：

```sh
python -m unittest experiment.tests.test_online_counting -v
```

该测试使用合成数据，不需要下载 SIT-PET 原始文件。当前正式的数据构建在 [data/preprocessing/](../data/preprocessing/README.md)，预测历史特征的时间截断在 [group_b/forecast/training/prepare_data.py](../group_b/forecast/training/prepare_data.py)。旧 A3 三点车辆确认方法**没有被新版 12 转向分类直接沿用**。归档回放假设的 200 ms 处理延迟并非真实接收时间验证。

独立实验的旧参考资料仍在 [data/experiment_data/](../data/experiment_data/README.md)，未在本次精简中删除。
