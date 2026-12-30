# MLSys·im against public serving measurements

This is the plan as written on 2026-12-19, before the freeze and the comparison. `RESULTS.md` has the results.

## Question

With every input fixed before the measurements are read, how much of the measured TTFT, TPOT and throughput of Llama-3.3-70B FP8 serving do MLSys·im's prefill and decode terms account for? The devices are H100, H200, B200, MI300X and MI325X. A second question is whether two measured additions, declared in advance, bring the terms closer:
- a time per layer from paper/data/gpu-tp-decode
- sustained memory bandwidth

`plan.json` is the declared plan. This file explains it.

## Measurements

The measurements come from the InferenceX public API by SemiAnalysis. It ran Llama-3.3-70B-Instruct FP8 every day from late September to late October 2025, with these engines:
- vLLM 0.10.2 on NVIDIA
- the ROCm build of vLLM 0.10.1 on AMD
- TensorRT-LLM 1.1.0rc2 on H200 and B200

Each run sweeps:
- three length pairs (1k/1k, 1k/8k, 8k/1k)
- tensor-parallel degrees 1 to 8
- concurrency 4 to 64 or 128

**What is included:**
- The study uses 429 fp8 configurations on devices in the MLSys·im registry.
- 96 of them run on one GPU. They are the primary set.
- The other 333 split the work over 2 to 8 GPUs. They are the secondary set and use the method of paper/data/gpu-tp-decode.

**What is excluded:**
- 252 configurations use fp4, which 0.3.3 does not support, or run on MI355X, which has no registry entry. They are not predicted.

**Window:**
- Only runs created from 2025-10-04 to 2025-10-09 are used, and only if their latest attempt started before 2025-10-10 00:00 UTC.
- The last change to a Llama-70B fp8 script or image was at 2025-10-03 00:20 UTC. A re-run keeps the commit its run was created on, so runs created on 2025-10-03 are left out.
- The benchmark client changed how it draws request lengths on 2025-10-10 at 19:59 UTC, and twice more in October. Each job times out after 3 hours, so a job of an attempt that started before 2025-10-10 used the earlier client.
- With that client each length is drawn uniformly from 0.8 to 1.0 times the target. One untimed request is sent before timing starts.
- Every configuration has 5 or 6 runs in the window.
- The target is the median over those runs, and the spread between them is reported with it.

**Which metric is compared:**
- The history responses give medians and p99s over requests, and no means. The study uses the medians.
- **TPOT** is (end-to-end latency - TTFT) / (output tokens - 1) for each request. The target is the median over requests.
- **TTFT** is the median over requests.
- **ITL** is not used. It is the gap between streamed chunks, and TensorRT-LLM streams 10 tokens per chunk.
- **Throughput per GPU** counts input and output tokens.

## Predictions

`predict.py` reads only `plan.json` and the uBenchX bandwidth files. It never reads a serving measurement.
- **TPOT:** MLSys·im's decode step, the helper `ServingModel` uses. It runs at batch = concurrency and at the mean context (mean input plus half the mean output), with compute and memory divided by the TP degree, plus 80 layers times the time per layer.
- **TTFT:** `ServingModel`'s prefill pass for one request of the mean input length, split ideally over the GPUs.
- **Throughput:** the client's closed loop replayed with the two predictions. It sends 10 × concurrency requests with lengths drawn as the client draws them, each to the first free slot, and divides the tokens by the time the last one ends. The last requests finish after the average, so this is 2% to 5% below the simple identity concurrency × (input + output) / end-to-end latency.

At TP 1 the TPOT and TTFT predictions equal `ServingModel`'s ITL and TTFT, and the tests check this. They leave out queueing, prefill mixed into decode steps, collectives and runtime overheads, so measurements are expected above them. paper.tex line 999 reads the gap above a weight-read floor as what the floor omits. These predictions are not floors, and rows that measure below them are reported as such.

| Variant | Efficiency | Time per layer | Bandwidth |
| --- | --- | --- | --- |
| V0, as shipped | 0.5 | 0 | datasheet |
| V1 | 0.5 | 0.052 ms (gpu-tp-decode, newer vLLM) | datasheet |
| V1h, sensitivity only | 0.5 | 0.086 ms (gpu-tp-decode, older vLLM) | datasheet |
| V2 | 0.5 | 0.052 ms | uBenchX mem-bw at 16 GiB |
| V3 | fitted once per device and engine | 0.052 ms | uBenchX |

**About V1's time per layer:**
- 0.052 ms was measured at batch 1. The gpu-tp-decode README says it is too low at batch 64, so V1 is expected to be below the measured TPOT at high concurrency.

**About V2's bandwidth:**
- uBenchX is InferenceX's own memory microbenchmark, run apart from the serving runs.
- It reaches 91% of the datasheet bandwidth on H100, 90% on H200, 83% on B200, 67% on MI300X and 68% on MI325X.

**About V3's efficiency:**
- It is fitted to the TTFT of one configuration per device and engine: 8k/1k, the smallest TP, concurrency 4.
- This follows `docs/accuracy.qmd` line 46.
- H100's smallest TP is 2, so its efficiency also absorbs collectives. An efficiency fitted on 8k prompts may transfer poorly to 1k prompts.

**About MI325X:**
- The registry has no fp8 rate for MI325X, so MLSys·im uses its FP16 peak, half of MI300X's fp8 rate. It is used as shipped, and every headline number is also reported without MI325X.

**S1 (secondary analysis):**
- S1 adds to V3 the prefills of the other requests. In steady state one request's lifetime contains the prefills of the other concurrency - 1 requests, and each one replaces a decode step: TPOT_S1 = TPOT_V3 + (concurrency - 1) × (TTFT_V3 - TPOT_V3) / (mean output tokens - 1).
- This term is outside MLSys·im and is reported beside V3 only.

## Flags

| Flag | Rows | Handling |
| --- | --- | --- |
| calibration | the 7 V3 calibration configurations | left out of every summary, for every variant |
| memory_limited | 10 configurations (8 at TP 1) where weights plus the KV cache of every request at full length exceed 90% of GPU memory, so the engine cannot run them all at once | reported as their own group, left out of pooled statistics |
| trt_batch_wait | 36 TensorRT-LLM configurations on 1k/1k below TP 8 (12 at TP 1), where the engine delays new prefills by up to 20 steps by design | their TTFT is reported as its own group and left out of pooled TTFT statistics |

## Reports

The headline statistics are on the primary set's pooled rows: 82 rows for TPOT and throughput, and 70 for TTFT.
- **H1:** for each metric, the geometric mean of predicted over measured for V0, and the median absolute error.
- **H2:** for TPOT and throughput, the per-row change in |log(predicted / measured)| from V0 to V1 and from V1 to V2. It is reported as the median change and the share of rows that improve.
- **H3:** the same as H1 for V3 on held-out rows.
- **Sensitivity checks:** H1 and H3 without MI325X, H1 and H3 on the secondary set, and the H2 change from V0 to V1h.

Everything else is descriptive. For each variant, metric and set, `summary.csv` reports:
- the geometric mean of predicted over measured
- the median and the largest absolute error
- the shares within 10% and 25%
- the share within the run-to-run spread

The breakdowns are by device and engine, TP, length pair and concurrency, and the flagged groups are listed on their own. No pass or fail bar is set, and every variant and row is reported.

## Limits

- Each GPU type ran on several runner clusters, and the rows do not record which one ran.
- One B200 runner cluster dropped a persistent cache on 2025-10-06, inside the window.
- The server tokenizes each prompt again and adds a BOS token, so input lengths can differ slightly from the drawn lengths.
- The engine versions are from 2025.

## Data terms

The InferenceX code is Apache-2.0. Its data has no stated terms. Until SemiAnalysis is asked, a contribution would include:
- the fetch script
- the snapshot hashes
- the predictions and the ratios

It would not include the measured values.

## What was seen before this plan

See `exposure_before_plan` in `plan.json` and HISTORY.md. In short:
- Configuration fields and the names of the metric keys were read to define the set, the window and the targets.
- One measured row outside the window was printed.
- A reviewer computed rough TPOT ratios at TP 1 on rows outside the window: 0.52 to 0.69 at concurrency 4, and 0.32 to 0.47 at 64.
- So V0 at TP 1 is not blind to the general level of the TPOT gap.

## Files and commands

| File | Role |
| --- | --- |
| `plan.json` | the declared plan |
| `fetch.py` | downloads the API responses and writes `manifest.json` with SHA-256 hashes |
| `predict.py` | blind predictions |
| `analyze.py` | targets, V3 calibration, ratios, summaries and headline statistics. It recomputes the blind predictions and refuses a predictions file that differs. |
| `tests/` | 21 tests. The analysis tests use synthetic measurements only. |

```bash
PYTHONPATH=MLSYSIM_SRC python predict.py plan.json SNAPSHOT_DIR predictions.csv
PYTHONPATH=MLSYSIM_SRC python analyze.py plan.json SNAPSHOT_DIR predictions.csv OUT_DIR
```

`MLSYSIM_SRC` is `mlsysim/` from cs249r_book at cf0eee281e.
