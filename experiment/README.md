# Vehicle Counting Timing Experiments

These archived SIT-PET experiments examine when an entering vehicle can first be counted using the trajectory observations available at that moment. The replay assumes a 200 ms processing delay. The comparison labels come from complete archived trajectories. See the current [data preparation pipeline](../data/preprocessing/README.md) and [turning-movement EDA](../data/eda/EDA_REPORT.md) for the main project.

## Published results

| Report | Scope |
| --- | --- |
| [V1 pilot](reports/v1/REPORT.md) | Eight source partitions for prefix confirmation, confirmation delay and comparison with a 15-minute buffer. [Protocol](docs/online_counting_pilot.md) |
| [V2 rule selection](reports/v2/REPORT.md) | Comparison of four rules on the original dates, followed by validation of the frozen choice on additional April dates. [Protocol](docs/online_counting_v2.md) · [Executed notebook](notebooks/02_online_counting_v2.ipynb) |
| [March validation](reports/march_validation/REPORT.md) | A separate seven-day replay of the frozen A3 rule and its persistence baseline. |
| [Category audit](reports/category_audit/REPORT.md) | A 70-trajectory review of classification disagreements, with case evidence, plots and review notes. |

V2 retained **A3**, the three-consecutive-point rule. On the original selection dates, A3 confirmed 99.55% of reference vehicles. B5 had higher agreement among confirmed events and reached 97.78% reference-vehicle coverage, below the predefined 98% minimum. The frozen A3 choice passed the April validation. [Decision record](docs/final_data_timing_solution.md) · [Frozen settings](configs/data_timing_solution.json)

## Files and entry points

| Path | Contents |
| --- | --- |
| [`configs/`](configs/) and [`docs/`](docs/) | Frozen protocols, the decision record and replay instructions. |
| `online_counting*.py` and `online_*_evaluation.py` | Counting rules, as-of snapshots and evaluation. |
| `run_*.py`, `audit_*.py` and `download_sources.py` | Replay, audit and source-download commands. |
| [`tests/`](tests/) | Tests for timing, deduplication and counting behavior. |
| [`notebooks/`](notebooks/) | Executed V2 notebook and its cell-based Python source. |
| [`reports/`](reports/) | Published reports, figures, machine-readable results and provenance. |
| `raw/`, `work/` and `cache/` | Git-ignored raw inputs, replay outputs and legacy local caches, respectively. |

## Verify or replay

Run the following command from the repository root to verify the published V1 and V2 artifact hashes and frozen protocols with the Python standard library.

```sh
python -m experiment.verify_reports
```

For tests or a full replay, follow the [reproduction guide](docs/reproduce.md) to stage the archived data and support files in a separate working directory.
