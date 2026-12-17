# Tensor-parallel decode follow-up: host time, replication and engine version

The first test, in `../gpu-tp-decode/`, split Llama models over 1 to 8 GPUs with tensor
parallelism (TP). It found a fixed cost in most cells, a part of each decode step that does
not shrink as GPUs are added. It could not say what that cost is made of. This follow-up
measures that, repeats the first test's main result and tries a newer engine.

## Answers

1. **How much of the fixed cost is the GPU waiting for the host (the CPU and the serving
   software)?** Less than half on all three GPU types: 37 to 38% on H100 and H200, and 43
   to 44% on A100. Most of it is GPU time that does not shrink.
2. **Does the first test's main result, 11.50 ms per step, come out again?** Yes. The mean
   of two runs on the same machine is 11.54 ms, 0.4% higher. The limit was 3%.
3. **What changes from vLLM 0.6.4.post1 to 0.35.0 on one machine?** Every step gets shorter,
   by 7 to 44%. The GPU almost stops waiting for the host. The GPU's own fixed cost falls
   by only 3 to 7%.

Llama-3.1-8B at batch 1 answers the first question, and Llama-3.1-70B on 8 GPUs at batch 1
the second. The two runs of each GPU type used one machine, so the numbers describe these
machines ("Limits").

## Method

- **Machines.** Four types, each with 8 GPUs and two runs: A100, H200, H100-A (the CPU and the
  machine of the first test's main result) and H100-B (H100 with another CPU model).
- **Measurement.** CUDA events give the time of each step (T) and the part in which the GPU
  works (G). Host time is H = T - G. W is a short wait for the host that G includes, so each
  share is computed with H and again with H + W.
- **Fixed cost.** The fit T(k) = a + b x P0(k) over k = 2, 4 and 8 GPUs, where P0 is the time
  to read the weights at full memory bandwidth. It splits a into a host part and a GPU part.
- **Proof that the method sees host time.** Every run adds known delays. A 1.0 ms delay on
  the CPU must come back in H within 10%, and one on the GPU must come back in G.
- **Rules first.** The questions, limits and analysis were written before the declared runs,
  and the analysis code has not changed since. Each run had to pass its checks before
  anyone looked at its results. No result was read until all the declared runs were in.

`RULES.md` has the full rules. `HISTORY.md` has every change to them, with its date and
reason, and the rehearsals.

## Results

### Runs

Ten runs finished. The A100, H200 and H100-A runs passed every check. H100-B failed the same
check four times, at TP 8:

| H100-B run | CPU delay, driver (0.90 to 1.10) | CPU delay, worker (0.90 to 1.10) | GPU delay's effect on H (0.10 ms at most) | Used |
| --- | --- | --- | --- | --- |
| 1 | 0.90 | 0.91 | -0.103 ms | no, repeated |
| 1, repeat | 0.99 | 0.895 | -0.019 ms | yes |
| 2 | 0.886 | 0.874 | -0.120 ms | no, repeated |
| 2, repeat | 0.91 | 0.857 | -0.051 ms | yes |

The rules allow one repeat, which replaces the first run whatever it shows. H100-B never had
a verdict, so no answer above depends on it. "H100-B's delays" below looks at the cause.

`pods.csv` lists every pod and its cost, $710.00 before the extra A100 run.

### 1. Host share of the fixed cost

Llama-3.1-8B, batch 1, vLLM 0.6.4.post1. Times are in ms, with one value per run. The
brackets are the widest 95% interval of the two runs. "Mostly GPU" needs both intervals below
0.5 in both runs.

| Machines | Fixed cost a | Host part | GPU part | Host share | Host share with W | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| H100-A | 2.76, 2.77 | 1.03, 1.05 | 1.73, 1.72 | 0.37, 0.38 (0.33 to 0.43) | 0.38, 0.39 (0.34 to 0.43) | mostly GPU |
| H200 | 2.90, 2.95 | 1.07, 1.11 | 1.83, 1.84 | 0.37, 0.38 (0.32 to 0.42) | 0.38, 0.39 (0.33 to 0.43) | mostly GPU |
| A100 | 3.48, 3.45 | 1.52, 1.49 | 1.96, 1.97 | 0.44, 0.43 (0.39 to 0.47) | 0.44 (0.40 to 0.48) | mostly GPU |
| H100-B | 3.06, 3.18 | 1.33, 1.45 | 1.73 | 0.43, 0.46 (0.39 to 0.50) | 0.44, 0.46 (0.40 to 0.51) | none, descriptive |

- H is close to 1 ms per step at every degree: 0.97 to 1.03 ms on H100-A, 0.99 to 1.06 ms on
  H200 and 1.29 to 1.47 ms on A100. At TP 8 that is about 30% of the step.
- The first test's data had suggested 0.34 on H100, 0.37 to 0.39 on H200 and 0.21 to 0.24 on
  A100. The A100 share is about twice that estimate.
- A100 is the closest to the limit. Its upper bound with W is 0.48.

**Does host time explain why GPU types differ?** Undetermined for both. The A100 runs have a
fixed cost about 0.7 ms higher than H100-A, and the estimate is that the host accounts for
64 to 68% of it, but the intervals include one half.

| Against H100-A | Pair | Difference in a (ms) | Of it, host (ms) | Host over total (95% interval) | Verdict |
| --- | --- | --- | --- | --- | --- |
| A100 | 1 | 0.72 | 0.49 | 0.68 (0.43 to 0.96) | undetermined |
| A100 | 2 | 0.69 | 0.44 | 0.64 (0.38 to 0.93) | undetermined |
| H200 | 1 | 0.14 | 0.04 | 0.29 (-1.17 to 2.25) | undetermined |
| H200 | 2 | 0.18 | 0.06 | 0.35 (-0.68 to 1.60) | undetermined |

### 2. Replication

Llama-3.1-70B, TP 8, batch 1 on H100-A took 11.53 and 11.55 ms. The first test's mean on that
machine was 11.50 ms. All 11 configurations that H100-A shares with the first test
are within 1.6% of it.

The A100 and H200 runs used other machines than the first test, with the same CPU models.
Their step times are within 1.4% (A100) and 2.2% (H200) of the first test's. This compares
whole steps only, because the first test could not measure H.

### 3. vLLM 0.6.4.post1 against 0.35.0

On H100-A, means of two runs, 128 prompt and 512 output tokens. Times are in ms. The last two
columns divide the measured step by P2, MLSys·im's fullest prediction.

| Model | TP | Step, 0.6.4 | Step, 0.35.0 | Ratio | H, 0.6.4 | H, 0.35.0 | G, 0.6.4 | G, 0.35.0 | Over P2, 0.6.4 | Over P2, 0.35.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8B, batch 1 | 1 | 7.37 | 6.44 | 0.873 | 0.56 | 0.03 | 6.83 | 6.41 | 1.53 | 1.34 |
| 8B, batch 1 | 2 | 5.45 | 4.22 | 0.774 | 0.97 | 0.03 | 4.53 | 4.19 | 2.21 | 1.71 |
| 8B, batch 1 | 4 | 4.01 | 2.88 | 0.719 | 0.98 | 0.03 | 3.07 | 2.84 | 2.87 | 2.06 |
| 8B, batch 1 | 8 | 3.44 | 2.32 | 0.673 | 1.03 | 0.04 | 2.44 | 2.27 | 3.27 | 2.20 |
| 8B, batch 64 | 1 | 10.60 | 8.07 | 0.761 | 2.40 | 0.03 | 8.27 | 8.06 | 1.84 | 1.40 |
| 8B, batch 64 | 2 | 8.32 | 5.29 | 0.636 | 2.85 | 0.03 | 5.52 | 5.26 | 2.76 | 1.75 |
| 8B, batch 64 | 4 | 7.06 | 3.94 | 0.558 | 2.87 | 0.03 | 4.28 | 3.90 | 4.05 | 2.26 |
| 8B, batch 64 | 8 | 6.58 | 3.74 | 0.569 | 2.86 | 0.04 | 3.76 | 3.67 | 5.07 | 2.88 |
| 70B, batch 1 | 2 | 29.52 | 27.50 | 0.932 | 1.01 | 0.03 | 28.57 | 27.46 | 1.39 | 1.29 |
| 70B, batch 1 | 4 | 17.51 | 15.70 | 0.897 | 1.08 | 0.03 | 16.51 | 15.64 | 1.59 | 1.42 |
| 70B, batch 1 | 8 | 11.54 | 10.16 | 0.880 | 1.07 | 0.04 | 10.49 | 10.05 | 1.80 | 1.59 |

| Cell | vLLM | Fixed cost a | Host part | GPU part | Shape of the steps |
| --- | --- | --- | --- | --- | --- |
| 8B, batch 1 | 0.6.4.post1 | 2.76, 2.77 | 1.03, 1.05 | 1.73, 1.72 | fixed per-step cost |
| 8B, batch 1 | 0.35.0 | 1.65, 1.66 | 0.04 | 1.61, 1.62 | fixed per-step cost |
| 8B, batch 64 | 0.6.4.post1 | 6.02 | 2.85, 2.89 | 3.16, 3.13 | fixed per-step cost |
| 8B, batch 64 | 0.35.0 | 3.07, 3.08 | 0.06, 0.04 | 3.01, 3.05 | neither |
| 70B, batch 1 | 0.6.4.post1 | 5.58, 5.54 | 1.09, 1.10 | 4.49, 4.44 | fixed per-step cost |
| 70B, batch 1 | 0.35.0 | 4.35, 4.21 | 0.03, 0.04 | 4.31, 4.17 | fixed per-step cost |

- **The host wait almost disappears.** H is 0.56 to 2.87 ms on 0.6.4.post1 and 0.03 to 0.04
  ms on 0.35.0. Version 0.35.0 schedules the next step while the GPU works. The added delays show the
  same: 1.0 ms more work in the scheduler changes its step by less than 0.01 ms, and the old
  version's by 1.0 to 1.1 ms. H on 0.35.0 is therefore host time the GPU waits for, and it is
  not all the work the host does.
- **"Neither"** means that no fit passed the first test's rule for that cell. The step barely
  changes from TP 4 to TP 8 there.
- **The GPU's fixed cost is still there.** For 8B at batch 1 it goes from 1.73 and 1.72 ms to
  1.61 and 1.62 ms.
- **MLSys·im predicts the new version better, and still too fast.** The 8B step at TP 8 and
  batch 1 takes 3.3 times the prediction on the old version and 2.2 times on the new one. For
  70B the ratios are 1.8 and 1.6.

### 4. Next to the paper's NIM points

Llama-3.1-70B, TP 4, batch 1 on H100-A, in ms. NIM ran Llama-3.3-70B, which has the same
architecture. The brackets divide each step by the NIM value. NIM's engine and release
differ, so this has no verdict.

| NIM point | Prompt/output tokens | NIM | vLLM 0.6.4.post1 | vLLM 0.35.0 |
| --- | --- | --- | --- | --- |
| NIM 1.5.0, fp16 | 200/200 | 19.11 | 17.66 (0.92) | 15.73 (0.82) |
| NIM 1.8.0, bf16 | 1000/1000 | 15.49 | 17.64 (1.14) | 15.77 (1.02) |

### Checks on the measurement

- **Two ways to time a step.** T comes from generations after the timed trials. Over the 196
  configurations and runs, T differs from the timed step by 0.5% in the median, by more than
  1% in 37 and by at most 3.6%. `report.txt` lists the 37 and `steps.csv` has them all.
- **GPU time against the profiler.** They agree within 4% in every configuration (limit 5%).
- **Slow generations.** On 0.6.4.post1, 80 of 1,520 generations had 0.1 s or more of extra
  host time. On 0.35.0 none of 440 did. They are in the means. The host share from medians is
  within 0.004 of the one from means.
- **One missing value.** H100-B run 1 has no H for 8B at TP 8 and batch 64, because T was 1.3%
  over the client's step time and the limit is 1%.

### H100-B's delays

I looked into this after reading the results, so it is a possible explanation and not a
tested one.

With one GPU every delay came back on H100-B too. With 8 GPUs, H is about 0.3 ms longer than
on H100-A. The driver's own time before the launch and after the forward is the same on both
within 0.02 ms, so the extra time is in scheduling the step and passing it to the workers.
Part of it goes away when the step gets longer, even when the added time is on the GPU. That
fits host work that runs while the GPU is busy and does not finish before the next step. A
longer step gives it time to finish, so up to 0.14 ms of a delay does not show. H on H100-B
may be uncertain by about that much.

### Extra A100 run

Not finished yet.

## Limits

- Llama in fp16 on one node, with two vLLM versions. TensorRT-LLM, other precisions
  and multi-node TP are outside this test.
- vLLM 0.35.0 changes many things at once (asynchronous scheduling, compiled graphs,
  attention backends, AllReduce). F3 compares the engines under the same settings,
  and the kernel categories, H and G show where the time moved.
- Two runs per pod type. That was too few to settle either device gap.
- The two A100 runs had the same 8 GPUs, and so did the two H200 runs. Their agreement shows
  how much two runs on one machine differ. It says nothing about other machines of the type.
  The pilots of both types ran on other machines, but pilots do not enter the results. The
  extra A100 run (change 22) adds one other machine, which is still a small sample.
- Gt and Gp come from one 64-step profile window per configuration. They are the busy
  times of kernels. On 0.35.0 the forward span in the same profiles is between 3% shorter
  and 3% longer than without the profiler, so a small effect on Gt and Gp is possible too.
- The level check does not cover the GPU time that goes with H + W ("Level check").
- G includes the idle gaps between kernels inside the graph. `profiles.csv` gives them per
  GPU type, as the forward span less the forward busy time.
- W takes the idle part of the launch call from the profile, which lengthens the call.
- The recovery rule can see a slow host only at TP 1 and 8, where the controls are. At TP 2
  and 4 there are two weaker checks: `t_over_itl`, which compares the span generations with
  the timed trials before them, and the agreement of the two runs.
- H100-B differs from H100-A in more than the CPU, so it is descriptive.
- H100-A is on Vast.ai and the other pod types are on RunPod. A device gap against H100-A
  therefore mixes the GPU, the CPU, the machine and the platform, as in the first test.
  The gaps against H100-B are on one platform and have no verdict.

## How to check this folder

From `mlsysim/`, with the repository's Python environment:

```bash
python paper/scripts/tp_followup/build_plan.py --check
python paper/scripts/predict_tp_decode.py --data paper/data/gpu-tp-followup --check
python paper/scripts/tp_followup/analyze.py --check
python paper/scripts/tp_followup/other_machines.py --check
python -m pytest tests/test_tp_followup_*.py
```

## Files

- `plan.json`: the declared plan, written by `../../scripts/tp_followup/build_plan.py`
  (`--check` fails if it differs).
- `l1-plan.json`: the rehearsal's plan.
- `predictions.csv`, `predictions.provenance.json`: MLSys·im's predictions.
- `requirements-v064.txt`, `requirements-v035.in`, `requirements-v035.txt`: the two
  environments' locks.
- `first-test-spans.csv`: the span definitions applied to the first test's traces by
  `../../scripts/tp_followup/first_test_spans.py`, one row per run, configuration and
  batch. Its H column is not a result, because its GPU times come from the profiler.
- `pods.csv`, `gates.csv`: every pod used, and every gate of the finished runs.
- `runs/<run>/`, one folder per pod run, written by the runner:
  - `manifest.json`, with the GPUs, driver, CPU, environments, board, bandwidth and
    collectives checks, every engine's settings and checks, and the size and SHA-256
    of each output file;
  - `trials.jsonl`, `spans.jsonl` (one summary per span generation) and
    `profiles.jsonl` (profile summaries), which the analysis reads;
  - `sampler.csv.gz`, the clock sampler's readings.
- `l1-runs/`, `pilot-runs/`: the same for L1 and the pilots. An L1 run also has
  `l1-checks.jsonl`, `l1-spans.jsonl` and `l1-engines.json` from `l1_checks.py`. The
  values behind each L1 gate go to `raw/JOB/l1-gates.json`.
- `other-runs/`: the place for the extra runs of change 18. Only the A100 one was run (change 22).
- `raw/`: the launcher's copies of each pod's logs and raw traces.
- Analysis output from `../../scripts/tp_followup/analyze.py`: `steps.csv`,
  `report.txt`, `host_share.csv`, `controls.csv`, `device_gap.csv`, `versions.csv`, `anchors.csv`,
  `profiles.csv` and `first_test.csv`. From `other_machines.py`: `other_machines.csv`.

`.gitignore` keeps `raw/`, the clock sampler files and the cost ledger out of this
repository, because they have account balances and pod logs. No committed file has an IP
address: `python paper/scripts/tp_followup/launch.py scan` searches for them.

Scripts in `../../scripts/tp_followup/`:

- `build_plan.py` (the plans), `analyze.py` (the analysis), `other_machines.py` (the extra
  runs), `first_test_spans.py`;
- `measure.py` (the runner), `profile_summary.py`, `bandwidth.py`, `sampler.py`, and
  the plugin package in `probe/`;
- `l1_checks.py` and `l1_gates.py` (L1, and the pilot gates);
- `launch.py` (pods on RunPod and Vast.ai, the cost ledger, the address scan) and
  `records.py` (`pods.csv` and `gates.csv`).

The first test's `measure_tp_decode.py`, `tp_collectives.py`, `gpu_energy_protocol.py`,
`predict_tp_decode.py`, `runpod_tp_decode.py` and `vast_tp_decode.py` are used as they are.
So are the functions of its `analyze_tp_decode.py`.
