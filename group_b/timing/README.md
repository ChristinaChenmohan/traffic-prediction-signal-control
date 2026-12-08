# Signal Timing

每 15 分钟用下一窗 12 类预测车流和四个进口的当前队列分配绿灯。一个信号周期 180 秒，同一套秒数在一个窗口内执行五轮。配时阶段的完整顺序、让行规则和 SUMO 步道问题见 [REPORT.md](REPORT.md)。

## 直接运行

在仓库根目录先运行 [车流预测](../forecast/README.md)，再运行：

```text
python group_b/timing/run.py
```

默认读取 `runs/forecast/`，用 2–4 月符合质量要求的小时生成训练标签，统一训练 MLP、KNN、SVR、随机森林、XGBoost，再用 5 月完整验证集回放排名。输出到 `runs/timing/`。若中断，用原命令继续。也可以用下面的命令做小批验证：

```text
python group_b/timing/run.py --sample --train-per-month 2 --val-episodes 2
```

`--traffic`、`--data`、`--output` 可指定路径。若使用单独安装的 SUMO，再通过 `--runtime` 指向包含其 `bin/` 目录的安装路径。安装仓库依赖后会自动尝试定位打包的 SUMO。

## 用已训练好的模型

[SVR 成品模型](svr.joblib) 放在本目录，C 组可直接加载。Python 中可导入 `group_b.timing.run.choose_green_times`，传入 12 个预测车流量和四个进口的队列，得到南北直行及右转、南北左转、东西直行及右转、东西左转的四个整数秒数。仿真和排队统计在 `sumo/replay.py`。

[sumo/](sumo/) 保存已验证的路网、信号连接映射和行人控制器。[参考灯态](sumo/reference_program.add.xml)是预热时使用的一组 180 秒配时，可用于查看相位顺序。校准 C 组路网后，需为该路网重新对应信号连接和斑马线。 [C 组接口](../../group_c/README.md)

已跑完的 [全量对比、逐窗口结果和行人警告](results/) 可用于图表和报告。
