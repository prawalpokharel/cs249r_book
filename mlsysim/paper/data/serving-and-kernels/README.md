# Full records of two MLSys·im studies

`study/` (part A) compares MLSys·im's prefill and decode predictions with public InferenceX measurements.
`kernels/` (part C) measures memory bandwidth and compute rates on rented GPUs. The summary tables are in
`mlsysim/paper/data/public-serving` and `mlsysim/paper/data/gpu-kernels` of the repository, and `tools/`
builds them from this folder.

| Path | What it has |
| --- | --- |
| `study/` | Part A's plan, code, tests, `HISTORY.md`, `RESULTS.md` and `FREEZE.sha256` |
| `out/` | Part A's frozen predictions and results. `s1-frozen/targets.csv` has the measured medians |
| `snapshots/` | The InferenceX data part A read, with hashes in `manifest.json` |
| `kernels/` | Part C's plan (`PLAN-C.md`, `plan.json`), code, tests, `HISTORY.md`, `RESULTS.md` and `FREEZE.sha256` |
| `kernels/runs/`, `kernels/pilot-runs/` | One folder per session, with every timing, the telemetry and the environment |
| `kernels/out/` | Part C's frozen predictions, analysis tables and part A's rows with the measured inputs |
| `tools/` | The scripts and README templates that build the pull request's CSV files and README tables |
| `SHA256SUMS` | A hash of every file here |

## Reading order

`kernels/RESULTS.md` and `study/RESULTS.md` have the results. `study/README.md` and `study/RESULTS.md` were
written before SemiAnalysis answered about its data. Their notes that the terms are open are out of date:
the answer is in `study/HISTORY.md`.

## Running the analysis again

Put `mlsysim/` from commit cf0eee281e at `src/mlsysim`. Part C's commands are in `kernels/README.md`. Part
A runs from this folder:

```bash
mkdir -p check
PYTHONPATH=src/mlsysim python study/predict.py study/plan.json snapshots/s1-20261219 check/predictions.csv
PYTHONPATH=src/mlsysim python study/analyze.py study/plan.json snapshots/s1-20261219 check/predictions.csv check/s1
```

`check/predictions.csv` and `check/s1/` match `out/predictions.csv` and `out/s1-frozen/` byte for byte. Then
`python tools/build_tables.py .` writes the pull request's CSV files to `mlsysim/paper/data/` inside this
folder, and `python tools/fill.py` fills the README tables from them. The READMEs in the repository differ
only in the link to this commit, which the templates leave as `ARCHIVE_URL`.

The READMEs' notes on MLSys·im 0.4.1 come from the same commands, run in a scratch copy of this folder with
`mlsysim/` from commit 4fda744133 at `src/mlsysim`. `kernels/predict_c.py` refuses a version other than the
one in `kernels/plan.json`, so set `mlsysim.version` there to 0.4.1. Part A's MI300X and MI325X predictions
change, so `kernels/v4.py` and `tools/build_tables.py` need part A's 0.4.1 outputs at `out/predictions.csv`
and `out/s1-frozen/`, with the new hash of `out/predictions.csv` in `study/FREEZE.sha256`.

The frozen files can be checked from this folder:

```bash
shasum -a 256 -c study/FREEZE.sha256 kernels/FREEZE.sha256
```

## What is left out

Account balances, a provider host name, and the providers' ids for pods, apps, uploads, workers and tasks in `launch.json` and
`tasks.json`. GPU UUIDs were never stored. Each GPU has a salted hash.

## Credit and licenses

- The files in `snapshots/`, and the measured values in `out/s1-frozen/targets.csv`, come from
  [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) by SemiAnalysis, under Apache 2.0
  (`snapshots/LICENSE`). The JSON responses are unchanged.
- The BabelStream numbers are based on BabelStream v5.0 with non-default array sizes.
  [BabelStream](https://github.com/UoB-HPC/BabelStream) is by the University of Bristol HPC group.
