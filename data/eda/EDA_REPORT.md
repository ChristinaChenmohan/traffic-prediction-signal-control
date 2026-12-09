# SIT-PET Turning Movement EDA

January–June 2025, Salzburg, Austria. The analysis uses the four [published EDA tables](README.md) from commit `9947906`, derived from the six monthly bundles introduced in `888e349`. The detailed table contains 69,504 rows across 17,376 unique UTC windows and four approaches.

## Findings

| Figure | Finding |
| --- | --- |
| [1. Observation window availability](figures/01_window_availability.png) | Vehicle observations passed in **12,215 of 17,376 windows (70.30%)**. Both vehicle and pedestrian observations passed in 12,213 windows. Monthly vehicle availability rose from 68.41% in January to 72.88% in June. The largest differences were within the day. At 03:00 local time, 2 of 724 windows across the hour passed, compared with 721 of 724 at 18:00. |
| [2. Turning movements by approach](figures/02_turning_movements.png) | West carried the most classified traffic, averaging **139.3 vehicles per valid 15-minute window**, followed by North at 74.9. Left turns made up **67.75%** of classified North traffic, while straight-through movements made up **92.62%** of classified South traffic. The North right count was 126 in valid windows. The channelized lane diverges upstream of the North observation point, so that count covers the observed main junction. |
| [3. Daily traffic profiles](figures/03_daily_profiles.png) | Among displayed weekday slots, North left turns peaked at a median of **90.5 vehicles at 06:45**, and West straight-through traffic peaked at **124 at 16:15**. On non-holiday weekends, the West straight-through peak was **99 at 18:00**. The public-holiday series records sample counts across nine dates. No holiday slot reached 10 valid windows. |
| [4. Classification coverage](figures/04_classification_coverage.png) | Repairs raised junction-wide classification from **87.30% to 91.03% (+3.73 percentage points)**. North gained **5.24 points** to 82.70%, and West gained **4.93 points** to 94.11%. North's post-repair monthly coverage still fell from **84.68% in January to 81.20% in June**. |
| [5. Approved turn repairs](figures/05_approved_repairs.png) | The tables reconcile to **156,841** repaired records. The short-tail rule toward the east exit accounted for **148,180 (94.48%)**. The largest restored movements were West straight-through (95,547) and North left (58,699). |

## Analysis rules

- Traffic charts use the three observed movement count fields from windows that pass the vehicle check. Observed zeros are retained and missing windows are excluded. The strong time-of-day pattern in missingness limits comparisons to sufficiently observed slots.
- Daily profiles use Vienna local quarter-hours, with weekdays, weekends and public holidays assigned to separate groups. A weekday or weekend profile is shown for a slot when at least 10 windows pass and at least 50% of that group's expected windows pass. Gray shading flags slots where either group falls short. Shaded bands span the interquartile range of the valid counts.
- Turn classification coverage divides classified left, straight and right events by all observed approach entries, including unresolved records and U-turns. Monthly and six-month rates are calculated from pooled counts. Partial observations from incomplete windows are included in this measure.

## Reproduce the figures

From the repository root, install the plotting dependencies and run the script. The figures were verified with Python 3.12.

```sh
python -m pip install pandas==2.3.3 numpy==2.2.6 matplotlib==3.10.8
python data/eda/plot_eda.py
```

The [script](plot_eda.py) checks the UTC grid, missing-value flags, window availability, classification totals and repair counts across the four inputs. It writes five PNG figures to `data/eda/figures/`. Use `--data` to select another directory containing the four source CSVs and `--output` to select a different figure directory.
