# 数据处理复现

## 直接使用或刷新 EDA

仓库已有 [1–6 月成品 ZIP](../model_data/)。从仓库根目录用以下命令导出 [A 组图表数据](../eda/README.md)：

```text
python data/preprocessing/scripts/export_eda.py
```

导出脚本核对 UTC 窗口、转向计数、质量标记和获准修订的数量。它用月包就可以运行。

## 从原始轨迹重建

把原始 SIT-PET v1.1 的 `tracks_YYYY-MM-DD.csv.gz` 放在同一目录，再从仓库根目录运行：

```text
python data/preprocessing/scripts/traffic_day.py --raw path/to/tracks --day 2025-01-01 --output runs/raw/day_check
python data/preprocessing/scripts/process_months.py --raw path/to/tracks --output runs/raw/monthly_baseline
python data/preprocessing/scripts/apply_turn_repairs.py --baseline runs/raw/monthly_baseline --output runs/raw/rebuilt_data
python data/preprocessing/scripts/export_eda.py --data runs/raw/rebuilt_data --output runs/raw/eda
```

- [traffic_day.py](scripts/traffic_day.py) 做单日轨迹校验和转向判定。第一条命令适合先试一天。
- [process_months.py](scripts/process_months.py) 做跨日和跨月归属、观测窗口检查、重复 ID 核查，并把四进口计数与核对表逐窗比对。
- [apply_turn_repairs.py](scripts/apply_turn_repairs.py) 从发布的 ZIP 读取获准修订，核对证据后更新转向、车流和质量表。重建包沿用发布包的行人、日历和修订证据表。
- [review_turn_repairs.py](scripts/review_turn_repairs.py) 保存生成修订候选时用到的原始轨迹复核逻辑。单独运行它需要原始轨迹以及北侧诊断表和尾迹审计表；按已有核准表重建时，使用上一条 `apply_turn_repairs.py` 命令即可。
- [raw_reference/](raw_reference/) 存放原始文件清单、路口围栏和既有入口计数核对表。

完成重建后，可以在 [车流预测](../../group_b/forecast/README.md) 和 [配时](../../group_b/timing/README.md) 的复现命令里加 `--data runs/raw/rebuilt_data`。 [数据处理报告](../REPORT.md)
