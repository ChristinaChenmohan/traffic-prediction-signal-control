# 车辆计数与转向识别实验

这里记录 SIT-PET 车流预测的两项新版验证，以及旧版 A3 实验中沿用的时间原则。当前 B 组正式流程见 [车流预测说明](../group_b/forecast/README.md)。

## 新版 12 类转向实验

| 实验 | 检查内容 | 主要结果 |
| --- | --- | --- |
| [历史特征防泄漏](turn_leakage/README.md) · [报告](turn_leakage/results/REPORT.md) | 独立复算正式历史车流特征，并用合成案例及真实轨迹检验预测时点的输入边界。 | 正式离线特征与独立复算一致。真实轨迹前缀回放中，截断后的可见末点可能被当作轨迹结束，导致提前计数。正式离线流程根据完整归档确定可用时点后再过滤，现有结果保持有效。 |
| [车辆转向盲判](turn_classification/README.md) · [AI 结果报告](turn_classification/results/ai_visual/REPORT.md) | 先对去标签的原始轨迹图作判断，锁定记录后再与正式标签比较。 | 双方都能明确判断的 151 条全部一致，证据不足和正式未知分别统计。151/151 是这批可比样本的看图一致率。敏感性试算中受影响的预测时点较少，当前保留现有离线流程。 |

这两项实验分别验证时点过滤和转向标签。实时接入还需核实真实的轨迹结束通知、数据接收、处理完成时间及当时能否确认转向。原始轨迹、盲审图包和中间结果由各实验的复现命令保存在 Git 忽略的目录。

## 旧 A3 的时间原则

- 历史输入只计入在预测起点已经可用的事件。晚确认的记录不会回填到先前生成的输入。
- 用首次入区时间决定车辆属于哪个 15 分钟窗，用信息可用时间决定某次预测是否可以使用它。

[时间口径说明](docs/time_rules.md)解释了这两条原则和新版用法。[旧 A3 示例代码](online_counting.py)及[合成测试](tests/test_online_counting.py)演示四进口的机动车首入区计数。[历史证据摘要](reports/time_evidence.json)记录了早期归档回放使用的假设和结果。完整旧实验可从[历史提交](https://github.com/ChristinaChenmohan/traffic-prediction-signal-control/blob/eefec423152c4830229c9b6fc966108018978a9d/experiment/README.md)追溯。

在仓库根目录运行旧 A3 的合成测试：

```bash
python -m unittest experiment.tests.test_online_counting -v
```

两个新版实验的复现命令、测试方法和证据范围见各自的说明。
