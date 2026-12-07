# Data Preprocessing

运行 B 组实验时可以直接使用 [model_data](../model_data/) 的六个月度 ZIP。若要重做数据处理，请先将原始 SIT-PET v1.1 的 `tracks_YYYY-MM-DD.csv.gz` 文件放进同一目录，再从仓库根目录运行：

```text
python data/preprocessing/scripts/traffic_day.py --raw path/to/tracks --day 2025-01-01 --output runs/raw/day_check
python data/preprocessing/scripts/process_months.py --raw path/to/tracks --output runs/raw/monthly_baseline
python data/preprocessing/scripts/apply_turn_repairs.py --baseline runs/raw/monthly_baseline --output runs/raw/rebuilt_data
```

`raw_reference/` 提供原始文件清单、路口围栏和入口计数核对。修订脚本默认从 `data/model_data/` 读取已核准的修订表，生成新的月度 ZIP。重建六个月后，在[车流预测](../../group_b/traffic_flow_forecasting/README.md)和[配时](../../group_b/signal_timing_optimization/README.md)的准备命令中，将 `--data` 指向 `runs/raw/rebuilt_data`。 [数据处理报告](../REPORT.md)
