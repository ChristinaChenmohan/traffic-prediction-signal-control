# Signal Timing Optimization

用未来 15 分钟的 12 类预测车流和当前队列给九套绿灯方案打分。SUMO 生成训练标签，并连续回放各方案。

- `models/` 包含五个配时成本模型。
- `pipeline/` 包含训练、验证和模型调用。
- `simulation/` 包含 SUMO 路网、信号方案和车辆、行人需求生成代码。

先完成车流预测训练和验证。从仓库根目录依次运行：

```text
python -m group_b.signal_timing_optimization.pipeline.train prepare --full --data data/model_data --traffic runs/forecast --output runs/timing
python -m group_b.signal_timing_optimization.pipeline.train smoke --output runs/timing
python -m group_b.signal_timing_optimization.pipeline.train training --output runs/timing
python -m group_b.signal_timing_optimization.pipeline.train fit --output runs/timing
```

试跑时可在第一步用 `--train-per-month 2 --val-episodes 2` 替换 `--full`，并使用新的输出目录。系统单独安装 SUMO 时，可用 `--runtime` 指定安装路径。

在 SUMO 中加载 `simulation/junction.net.xml` 和 `simulation/signal_programs.add.xml`，并提供该次回放的需求文件。模型调用在 `pipeline/apply_timing.py`。也可从仓库根目录运行 `python -m group_b.signal_timing_optimization.pipeline.apply_timing input.json --run path/to/timing` 得到信号方案编号。

### C 组直接使用

定版模型在 [artifacts/svr.joblib](artifacts/svr.joblib)。调用 `choose_plan(forecast, queues)` 或运行 `python -m group_b.signal_timing_optimization.pipeline.apply_timing input.json` 即可用这份模型选配时。若要使用自己训练目录中的模型，再指定 `--run`。

全量 5 月验证选中 SVR。相对同规则下的固定配时，车辆等待降低 **9.7%**，期末排队降低 **13.0%**。6 月留给 C 组独立检验。 [配时报告](REPORT.md)
