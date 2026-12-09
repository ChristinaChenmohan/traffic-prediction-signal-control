# 旧版车辆计数实验的辅助资料（归档）

本目录保留历史 A3/V1/V2 车辆计数实验使用的参考数据和原始出处；**不是**当前 12 类转向预测的正式训练集。其主流程已经不再调用这些文件。

- `raw/`：旧实验的进口围栏、SIT-PET 数据说明和许可证。
- `processed/`：原始轨迹来源索引和旧版 15 分钟天气/车流参考网格。
- `support/`：旧版组员 A 的下载代码、ZIP 内文件索引和环境依赖。这些代码按原目录布局写成，当前仓库不再保证开箱即用。

本次只精简了 [experiment/](../../experiment/README.md)，留下对**时间截断不使用未来信息**和**事件时间/可用时间分离**的示例、测试和证据摘要。

如果确实需要恢复旧版全部 V1/V2 复现入口和报表，请检出 [精简前的固定 Git 提交](https://github.com/ChristinaChenmohan/traffic-prediction-signal-control/blob/eefec423152c4830229c9b6fc966108018978a9d/experiment/README.md)，使用当时的完整代码和历史复现说明。不要在当前 `main` 运行已删除的旧 `verify_reports` / `download_sources` 命令。

当前主数据及复现方法请看 [data/README.md](../README.md) 与 [新版数据处理](../preprocessing/README.md)。
