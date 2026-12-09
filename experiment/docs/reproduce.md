# Reproduce the Archived Vehicle Counting Experiments

From the repository root, `python -m experiment.verify_reports` verifies the published V1 and V2 artifacts and frozen protocols without downloading trajectories. The executed [V2 notebook](../notebooks/02_online_counting_v2.ipynb) reads the published results.

## Prepare a replay workspace

The archived scripts expect the original `data/raw/`, `data/processed/` and `group_a/` paths. The supporting files now live under [`data/experiment_data/`](../../data/experiment_data/README.md). The following PowerShell commands stage a fresh copy under the Git-ignored `runs/` directory. The Git archive contains tracked files only, so the copy excludes existing local raw data and caches.

```powershell
$replay = Join-Path $PWD.Path ("runs/experiment-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $replay -ErrorAction Stop | Out-Null
$archive = Join-Path $replay 'source.tar'
git archive --format=tar "--output=$archive" HEAD experiment data/experiment_data
if ($LASTEXITCODE -ne 0) { throw 'Could not archive the experiment files.' }
tar -xf $archive -C $replay
if ($LASTEXITCODE -ne 0) { throw 'Could not extract the experiment files.' }

$support = Join-Path $replay 'data/experiment_data'
Copy-Item -LiteralPath (Join-Path $support 'raw') -Destination (Join-Path $replay 'data/raw') -Recurse -ErrorAction Stop
Copy-Item -LiteralPath (Join-Path $support 'processed') -Destination (Join-Path $replay 'data/processed') -Recurse -ErrorAction Stop
Copy-Item -LiteralPath (Join-Path $support 'support/group_a') -Destination (Join-Path $replay 'group_a') -Recurse -ErrorAction Stop
Set-Location -LiteralPath $replay
```

Run the remaining commands from this workspace with Python 3.14.3. The dependency file resolves the restored `group_a/` requirements inside the workspace.

```sh
python -m pip install -r experiment/requirements.txt
python -m unittest discover -s experiment/tests -v
```

## Replay V1 and V2

The two rounds use 14 source partitions totaling about 3.2 GB. Place any existing partitions under `data/raw/sitpet/tracks/` in the replay workspace. The downloader reuses matching files there, saves missing partitions under `experiment/raw/` and verifies their SHA-256 hashes.

Run V1 once to produce the cases for the targeted audit, then run it again to incorporate the audit results.

```sh
python -m experiment.download_sources --group v1
python -m experiment.run_online_counting_pilot
python -m experiment.audit_online_counting_samples
python -m experiment.run_online_counting_pilot
```

For V2, run the existing-date phase first to write the selection lock. Then obtain the April partitions and evaluate the locked rule.

```sh
python -m experiment.run_online_counting_v2 --existing-only
python -m experiment.download_sources --group v2
python -m experiment.run_online_counting_v2
```

New results are written to `experiment/work/v1/` and `experiment/work/v2/` inside the replay workspace. To review the new results in the notebook, run `python -m experiment.publish_reports` **inside that workspace**. The command copies the compact outputs into the workspace's `experiment/reports/`. Then run `python group_a/scripts/build_preprocessing_notebook.py --source experiment/notebooks/02_online_counting_v2.py --execute`.

## Replay the supplemental checks

For the [March validation](../reports/march_validation/REPORT.md), place the March 9–16 source partitions in the example input directory or pass their actual directory with `--raw-dir`. The March 9 partition provides replay context.

```sh
python -m experiment.run_march_validation --start 2025-03-10 --raw-dir data/raw/sitpet/tracks --output experiment/work/march_validation.json
```

For the [category audit](../reports/category_audit/REPORT.md), pass a directory with all seven source partitions from May 26 through June 1, 2025. This command regenerates the measurements and track excerpts. The published `review.csv` contains the corresponding review judgments.

```sh
python -m experiment.audit_vehicle_categories --raw-dir data/raw/sitpet/tracks --output-dir experiment/work/category_audit
```
