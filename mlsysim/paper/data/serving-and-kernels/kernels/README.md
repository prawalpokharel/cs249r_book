# MLSys·im against measured GPU limits (part C)

Frozen on 2026-12-19 before the first run. The pilots started on 2026-12-19. The 28 counted sessions, on 28 GPUs, ran from 2026-12-20 to 2026-12-22. `RESULTS.md` has the results and `HISTORY.md` logs every change since the freeze.

Part A (`../study/`) compares MLSys·im with public serving measurements. Part C measures the two hardware numbers MLSys·im predicts from, memory bandwidth and the compute rate scaled by an efficiency η, on rented GPUs. It then checks how well the roofline predicts transformer kernels once the measured values are used. `plan.json` is the declared plan that the code reads. The rules are explained below.

## Questions

1. What fraction of the registry bandwidth do streaming kernels reach on each device?
2. What fraction of the registry rate do large square GEMMs reach, for each device and precision?
3. For transformer-shaped matrix products, does MLSys·im's compute-or-memory label match the measured regime? Where is the measured knee?
4. With the inputs from questions 1 and 2 (prediction set C1), how close does the roofline come on kernels that were not used to measure them?
5. Do those inputs predict part A's NVIDIA serving rows as well as A's V2 and V3 (variant V4)?

No pass or fail bar is set.

## Devices and sessions

The devices are H100 SXM, H200, B200, A100 SXM4 80 GB, B300 and L4. Each is an MLSys·im registry entry. A session is one rented GPU running every pass of the suite. `plan.json` lists the sessions per provider:
- Runware Serverless: A100, H100 and B300.
- RunPod: H200, B200 and L4, plus one H100 and three A100 sessions. They check the results across providers and, for the A100, across its 400 W and 500 W power limits.

A session counts as an instance only when:
- every environment check passed,
- every result reports the same GPU hash at its start and end, and
- that hash differs from every counted session of the same device.

Runware does not let a user pick the GPU, and in the pilot it gave one A100 to three sessions in a row. So each device's Runware sessions run as one parallel group (`--parallel N`, one launcher per `--slot`). Each slot has its own app and worker, so the group gets N different GPUs. A session that never got a worker is recorded as `no_gpu` and does not use the device's extra session.

The GPU UUID is never stored. Results contain sha256(salt + UUID) with a private salt (`launchlib.py`).

## What is measured

`grid.py` expands `plan.json` into points with stable ids:

| Unit | Points |
| --- | --- |
| `bandwidth` | PyTorch read (`torch.sum`), copy and triad over bf16 arrays, from 1 MiB to 16 GiB of bytes touched |
| `babelstream` | BabelStream v5.0, CUDA backend, as a cross-check |
| `gemm_square` | Square GEMMs from 256 to 16384 in fp32, tf32, fp16, bf16, fp8 and fp8 without fast accumulation |
| `gemm_shapes:MODEL:PRECISION` | The four per-layer weight matrices of Llama-3-8B and 70B at token counts M from 1 to 8192 |
| `attention_prefill` | Causal SDPA prefill at sequence lengths 512 to 16384 |
| `attention_decode` | SDPA decode at batch 1 to 256 and context 1k to 32k |

A100 has no fp8 points. Each session runs three passes, each in a rotated unit order. An environment unit runs before every pass. It records versions, the GPU, NVML limits and modes, and runs small correctness checks.

**Timing** (`suite/timing.py`): every point is warmed up, then profiled for a few calls. The kernels' own device time picks the method, so host launch cost can't move a point across the 5 ms line. Longer kernels get CUDA events around each iteration. Shorter ones get a CUDA graph of back-to-back launches, sized to about 5 ms of device time per replay, with replay counts sized from the replay time. The line was 50 µs at the freeze. The A100 smoke pilot showed that under Runware's gVisor sandbox, event times were up to 3.1 times the device time below 150 µs and still 5% high at 540 µs, so the line moved (`HISTORY.md`). 24 declared points are timed both ways in every session, 18 near the old line and 6 near the new one. On the B300 the profiler recorded no kernel activity under gVisor, so a point with no profiler time gets its device time from short graph replays (`probe_s`), grown until the host's launch cost no longer counts. Operands rotate through enough copies to exceed 3 times the L2 size, so each iteration reads from HBM. Model-shaped GEMMs with M up to 64 are also timed warm.

**Telemetry** (`suite/telemetry.py`): a separate process samples NVML at 10 Hz for clocks, temperature, power and clock event reasons. A point whose timed loop ran during a thermal or hardware slowdown is flagged. A point with no readable sample is marked unknown. Every table is reported for all values and for clean values, which leave out flagged and unknown ones.

**Software** (`container/`): the same pinned CUDA 12.9.1 base image, the same hash-locked Python packages (PyTorch 2.13.0 with CUDA 12.9 libraries) and the same BabelStream build on both providers.

## Predictions

`predict_c.py` writes MLSys·im's prediction for every point from the registry alone, before any measurement:
- time from `calc_bottleneck`, the function `Engine.solve` uses
- η 0.5 on the rate from `peak_for_precision`
- registry bandwidth

The counting rules are in `grid.py`. Rates that `peak_for_precision` takes from `peak_flops` because the registry has no entry are marked as fallbacks: L4 tf32, fp16, bf16 and fp8, B300 fp32 and tf32, and H200 fp16 and bf16.

## Analysis

`analyze_c.py` reads only counted sessions. It first recomputes the frozen predictions and stops if any differs. It aggregates as the median per pass, then per instance, then across instances, and reports the min and max over instances. It writes:
- `sustained.csv` and `bandwidth.csv`: question 1, with uBenchX beside H100, H200 and B200
- `eta.csv`: question 2, with fallback cells given a measured rate in place of an η
- `knees.csv`, `labels.csv`, `label_summary.csv`: question 3
- `held_out.csv`, `q4.csv`: question 4
- `per_instance.csv`: every instance's bandwidth, square-GEMM rate, η and knee, with provider, cloud and telemetry shares
- `instances.csv`, `problems.csv`: per-instance environment and telemetry, and every skipped or failed point
- `timing_check.csv`: each point's median against its profiler device time, and the second method on the comparison points
- `v4_inputs.json`: the inputs of V4

`power_split.py` writes `power_split.csv` and `power_split_labels.csv`: the same statistics for each group of cards with one power limit. It was added after the first A100 results showed two limits, and frozen before the last 12 sessions finished.

The copy bandwidth on H200 and B200 is the speed of a copy inside a CUDA graph, which is slower than a direct copy (`RESULTS.md`). Use the read bandwidth.

`v4.py` checks part A's `FREEZE.sha256` and snapshot manifest, then predicts A's NVIDIA rows with those inputs through A's own `predict.py`. It reports V2, V3 and V4 on the same pooled primary rows. A's files are not changed.

## Running

Tests run on a Mac with CPU PyTorch:

```bash
python -m pytest kernels/tests -q
```

The launchers create nothing without `--spend`:

```bash
python kernels/launch_runware.py plan
```

```bash
python kernels/launch_runpod.py plan
```

After the sessions:

```bash
python kernels/predict_c.py kernels/out/predictions
```

```bash
python kernels/analyze_c.py kernels/out/predictions kernels/out/analysis
```

```bash
python kernels/power_split.py kernels/out/predictions kernels/out/analysis
```

```bash
python kernels/v4.py kernels/out/analysis/v4_inputs.json kernels/out/v4
```

## Sources and licences

- BabelStream (University of Bristol HPC), commit f6ae48de8994, used unmodified. Its licence asks that published results follow its Run Rules or be clearly labelled. This study labels them "based on BabelStream v5.0, non-default array sizes".
- Llama-3 shapes come from Meta's model configs, linked in `plan.json`.
- The uBenchX bandwidth values and part A's serving data come from InferenceX by SemiAnalysis. Its maintainer confirmed that the data is covered by Apache 2.0 and asked for credit.
