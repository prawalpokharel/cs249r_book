# Option C: measured GPU limits for MLSys·im

This public copy leaves out account balances and notes on budget approvals, so its hash differs from the one in `HISTORY.md`.

Plan, revision 6, 2026-12-22. Revision 3 was frozen with the code before the pilot (`kernels/FREEZE.sha256`). Revision 4 moved the timing line after the A100 smoke pilot, as step 5 allows. Revision 5 redoes the Runware budget from the pilots, starts each device's Runware sessions together, and measures B300 device time without the profiler. Revision 6 adds two A100 sessions because the A100s turned out to have two power limits, moves the Community Cloud sessions to Secure Cloud, and redoes the RunPod budget. It was written after 16 of the 26 planned sessions were done. `kernels/HISTORY.md` logs each pilot and every change since the freeze.

## Why this study

MLSys·im predicts time from two hardware numbers: memory bandwidth and peak FLOP/s, with peak FLOP/s scaled by an efficiency η. The paper already says what users should do with these numbers:
- Its "Pitfall: using peak bandwidth" says sustained bandwidth can be lower than the datasheet, and users "should derate `memory.bandwidth` explicitly".
- Its software section says an assumed η is not an independently predicted quantity.

This study measures both derates on real GPUs and checks how far they transfer to other kernels. The registry is not changed. The output is a measured table that users can apply with `model_copy`, plus evidence of how well the roofline predicts real transformer kernels once the measured values are used.

It also feeds Option A. A's frozen comparison used bandwidth from InferenceX's own microbenchmark and an η fitted on serving data. C supplies both inputs from independent kernel measurements, so A's NVIDIA rows can be predicted again with nothing fitted on serving data (V4 below).

## Questions

1. **Sustained bandwidth.** What fraction of the registry bandwidth do streaming kernels reach on each device?
2. **Compute efficiency.** What fraction of the registry rate do large square GEMMs reach, for each device and precision?
3. **Bound labels.** For transformer-shaped matrix products, does MLSys·im's compute-or-memory label match the measured regime? Where does the measured knee sit against the predicted one?
4. **Held-out prediction.** With the bandwidth and η from questions 1 and 2, how close does the roofline come on kernels that were not used to measure them?
5. **A, extended as V4.** Do kernel-measured inputs predict A's NVIDIA serving rows as well as A's V2 and V3?

No pass or fail bar is set. Every device, kernel and point is reported.

## Devices

Only devices in the MLSys·im registry are measured, because each result is compared with a registry entry.

| Device | Registry key | Instances | Why |
| --- | --- | --- | --- |
| H100 SXM | `H100` | 4 Runware, 1 RunPod Secure | in A's serving data, two providers |
| H200 SXM | `H200` | 5 RunPod Secure | in A's serving data |
| B200 | `B200` | 5 RunPod Secure | in A's serving data |
| A100 SXM4 80 GB | `A100` | 4 Runware, 3 RunPod Secure | the paper's A100-to-H100 fallacy, two providers and two power limits |
| B300 | `B300` | 3 Runware | Blackwell Ultra, registry breadth |
| L4 | `L4` | 3 RunPod Secure | low-end inference GPU, registry breadth |

An instance is one session on one physical GPU. Five instances per GPU type give a usable spread across GPUs of the same model. Three is the floor for the two breadth devices. For H100 and A100 the provider is tied to the instance, so the RunPod instances are also shown on their own.

**A100 power limits (added 2026-12-22, after seeing data).** The four Runware A100s have a 500 W power limit. The RunPod A100 has 400 W, which is the registry's TDP. On large tf32, fp16 and bf16 GEMMs the 400 W card is about 10% slower, and its lower clock explains the gap. So the A100 results are reported for each power limit separately, beside the pooled value. One 400 W card is below the floor of three, so two more RunPod sessions are run. They count whichever power limit they draw, so no card is picked by its result. They are labelled as added after the freeze. Every device's power limit is reported beside its results.

**Left out, with reasons:**
- **L40S** (in the first options note) is not in the registry.
- **MI300X and MI325X.** No single GPU was rentable on RunPod or Vast.ai on 2026-12-19. V4 does not cover the AMD rows.
- **H100 PCIe** had no stock on RunPod.

**Identity check.** A session measures only if NVML reports the expected name, for example "NVIDIA H100 80GB HBM3". Runware's catalog lists its H100 only as "80 GB HBM", so this check also confirms the SXM part. Each GPU's UUID is stored as a salted hash. A session whose hash repeats an earlier one for that device does not count as a new instance. At most one extra session per device is run for this. A device that still has fewer instances is reported with the number it has. Runware gave one A100 to three pilot sessions in a row. So each device's Runware sessions start together, each with its own app and worker, and each worker has a GPU of its own. A session that Runware never gives a worker measures nothing and does not use the extra session.

## Measurements

**Software.** One container recipe is used everywhere:
- a pinned public CUDA base and a pinned PyTorch build. On the B300 (compute capability 10.3) the pilot records `torch.cuda.get_arch_list()` and runs the environment unit's correctness checks (bf16 GEMM, fp8 GEMM and pinned SDPA backends against references) on the device itself
- pinned Python packages with hashes
- fixed math flags: `allow_tf32`, the fp16 and bf16 reduced-precision reduction flags, and `_scaled_mm` with bf16 output
- fp8 runs with `use_fast_accum=True` as the primary mode. The square GEMMs also run with `False`, reported beside it.
- inputs drawn from a fixed-seed normal distribution, because GEMM power depends on the data
- weights stored as `(N, K)` and applied as `x @ W.T`, as `nn.Linear` does

A100 has no fp8 units, so its fp8 points are skipped.

Each session runs the full suite three times, in a rotated order, so slow drift shows up as a pass effect.

**1. Environment and telemetry.**
- Before and after every part: driver, CUDA, PyTorch and cuBLAS versions, GPU name, memory size, ECC mode, MIG mode, power limit, and default and maximum clocks.
- During every timed point: a separate process samples NVML at 10 Hz for SM and memory clocks, temperature, power and throttle reasons.
- Each point's telemetry window is its timed loop. Points that ran during a thermal or hardware slowdown are flagged and reported with and without those points. A point with no telemetry samples is marked unknown, left out of the "without" set and counted. Running at the software power cap is normal for large GEMMs, so it is recorded and reported beside each result without dropping points.

**2. Memory bandwidth** (fit set for question 1).
- PyTorch kernels timed per iteration: read-only (`torch.sum` over a bf16 tensor), copy and triad.
- Total bytes touched run from 1 MiB to 16 GiB.
- BabelStream at a pinned commit (CUDA backend) runs as a cross-check. It reports rates from the fastest iteration, and the report says so.
- **The device's sustained bandwidth is the median read-only rate at 16 GiB.** Decode mostly reads, and 16 GiB matches uBenchX's largest transfer size. Copy and triad are reported beside it.

**3. Square GEMMs** (fit set for question 2).
- Sizes 256 to 16384, in fp32, tf32, fp16, bf16, and fp8 (e4m3 with per-tensor scales, through `torch._scaled_mm`) where the GPU has it.
- **η for a precision is the mean of the median rates at 8192 and 16384, divided by the rate MLSys·im uses** (`peak_for_precision`).
- That function falls back to another rate when the registry has no entry for a precision. The fallback cells are flagged:
  - L4 tf32, fp16, bf16 and fp8 fall back to 121 TFLOP/s.
  - B300 fp32 and tf32 fall back to 2250.
  - H200 fp16 and bf16 fall back to its peak of 989, which is the right value.
- A second column gives each cell's datasheet dense rate, with its source. In a fallback cell, η against the registry can exceed 1, and `Engine.solve` refuses η above 1. These cells get a measured `precision_flops` value in the table. They get no η.

**4. Transformer-shaped matrix products** (held out).
- The per-layer weight matrices of Llama-3-8B and Llama-3-70B from Meta's configs: fused QKV, output, fused gate and up, and down. The registry has no FFN width, and its parameter counts (8.03B and 70.6B) match these configs.
- Token counts M: powers of 2 from 1 to 8192, plus 48, 96, 192, 384 and 768 (the midpoints of each octave from 32 to 1024).
- fp16, bf16 and fp8.
- Cold-cache timing: the kernel cycles through several copies of its operands that together exceed 3 times the L2 size, so each iteration reads from HBM. Warm-cache timing is also kept for M up to 64.

**5. Attention** (held out).
- Causal prefill through PyTorch SDPA at sequence lengths 512 to 16384, with the two models' head counts and head size, and `enable_gqa`.
- Decode attention through SDPA with one query, at batch 1 to 256 and context 1k to 32k. KV caches are rotated through copies that exceed 3 times the L2 size. Serving engines use split-KV decode kernels, so this part measures SDPA decode only.
- The backend order is pinned with `sdpa_kernel` (Flash, then cuDNN, then memory-efficient), entered once around each point. The kernel names are logged with the PyTorch profiler for every point.
- A point is skipped when its tensors would use more than 80% of device memory (for example batch 256 at 32k on the L4). Every skip is listed.

**Timing.**
- Each unit starts with 5 s of bf16 GEMMs to bring clocks up.
- Every point gets at least 10 warm-up iterations and 0.5 s of warm-up. Then the PyTorch profiler records up to 5 calls, which gives the kernels' own device time per call and their names.
- If the profiler records no kernels, short CUDA graph replays give the device time per call. The graph grows until one replay takes at least 1 ms, so the host's launch cost stops counting. The B300 smoke pilot needed this, because its profiler recorded no kernel activity under gVisor. Those points have no kernel names.
- That device time picks the method, so host launch cost cannot move a point across the line.
- Kernels that run at least 5 ms: CUDA events around each iteration, at least 30 timed iterations and 0.5 s of timing.
- Shorter kernels: a CUDA graph of back-to-back launches. Each graph has enough launches for 5 ms of device time, at most 100, and at least one per cold-cache copy. Warm-up replays fill 0.5 s, then replays are timed for at least 0.5 s and each is divided by its launch count. This removes launch gaps.
- The line was 50 µs at the freeze. Runware runs containers under gVisor, and the A100 smoke pilot measured about 100 to 170 µs of host time per event-loop iteration. Event times were 3.1 times the profiler's device time at 57 µs, 1.4 times at 150 µs and 1.05 times at 540 µs, and within 0.2% from 4 ms up. Graph replays matched the device time at every size. So the line moved to 5 ms before any main session.
- In every session, 24 declared points are timed both ways: 18 near the original 50 µs line and 6 near the 5 ms line on every device. The analysis compares every point's median with its profiler device time.
- Each point keeps the median, the interquartile range and up to 2,000 stored iteration times.

**Aggregation and intervals.**
- Median per pass, then median per instance, then median across instances.
- Every instance's value is reported, with the min-to-max range across instances. For five instances that range covers the population median with probability 93.75%, and for three with 75%.

## Predictions, written before any run

`predict_c.py` writes MLSys·im's prediction for every point from the registry alone:
- time from `calc_bottleneck` (the function `Engine.solve` uses), at η 0.5, the `peak_for_precision` rate and registry bandwidth
- the bound label and the predicted knee

**Counting rules**, declared with the code:
- **GEMM work:** 2MNK FLOPs.
- **GEMM traffic:** input, weight and output each moved once, M·K·a + K·N·w + M·N·o bytes. For fp8 the inputs are 1 byte and the output is bf16. This is the least traffic the kernel can have. MLSys·im's `Engine.solve` counts a whole model's traffic differently, so this rule belongs to C.
- **Prefill attention:** 4·B·H·S·(S/2)·d FLOPs, with S/2 keys per query as in `_prefill_time`. Q, K, V and O are each moved once, with K and V sized by the KV head count.
- **Decode attention:** 4·B·H·L·d FLOPs, with the KV cache read once plus Q and O.
- No dispatch time is added to kernel predictions.

**Prediction sets:**
- **Registry.** Written and hashed before the first paid run.
- **C1.** After the runs, C1 uses only the fit set: the sustained bandwidth from part 2 and η from part 3. It predicts parts 4 and 5. Nothing from parts 4 and 5 is fitted. In fallback cells, C1 uses the measured `precision_flops` value with η 1.

## Analysis

| Question | Reported |
| --- | --- |
| 1 | Sustained, copy and triad bandwidth over registry bandwidth, per device and instance. Compared with uBenchX (H100 3053, H200 4305, B200 6605 GB/s) at 16 GiB only. The uBenchX kernel is not documented in A's snapshot. |
| 2 | η per device and precision, the fallback flags, the datasheet column and the measured `precision_flops` values. |
| 3 | The measured knee from a least-squares fit of log t = log max(a, b·M), with the knee at M = a/b and a min-to-max range over instances. Compared with the knee predicted at η 0.5 and with C1's. Label agreement on points more than one octave from the measured knee. |
| 4 | For each declared group, the geometric mean of predicted over measured time, the median absolute error, and the shares within 10% and 25%, for the registry prediction and C1. Groups: GEMMs at M up to 16, M 32 to 768, M from 1024, prefill attention, decode attention. |
| 5 | V4 beside A's V2 and V3 (see below). |

### V4, declared and hashed before it is computed

- **Rows:** A's primary pooled rows for H100, H200 and B200, without A's calibration configurations. AMD rows are not covered.
- **Bandwidth:** each device's sustained bandwidth from part 2 (median read-only rate at 16 GiB, median across instances).
- **η:** each device's fp8 η from part 3 (square GEMMs, the fit set), median across instances.
- **Time per layer:** 0.052 ms, as in V1 to V3.
- **Statistics:** A's H1 and H3 statistics for TTFT, TPOT and throughput: the geometric mean of predicted over measured and the median absolute error.
- **Code:** a new script that imports A's `predict.py` after checking A's `FREEZE.sha256`, and runs on A's archived MLSys·im source.

A's frozen files and results are not changed.

**Exposure note.** A's results, including V3's fitted η values (0.37 to 0.57 on NVIDIA), were known when V4 was designed. V4's inputs come from measurements not yet taken, and its rules are fixed before them.

## Integrity

- **Frozen first.** Before the first paid main session, these are hashed:
  - the plan
  - the suite and both launchers
  - the prediction code and the registry predictions
  - the analysis code: aggregation, knee fit, intervals, flags, groups and V4
- **Pilots** check the setup only. They are labelled as pilot and left out of every result. A change after a pilot means a new freeze with the reason logged in HISTORY.md, before any main session.
- **Run records.** Every run keeps:
  - provider, region, GPU type and the price it was billed at
  - the hashed GPU UUID, the environment and the full telemetry
  - all stored timings
- **Manifest.** A hash manifest covers every raw file.
- **Licences.** The study code is Apache-2.0. BabelStream's own licence is checked and it is cited as its authors ask. Results credit InferenceX for the uBenchX and serving data, which its maintainer confirmed are covered by Apache 2.0.

## Where it runs

### Runware Serverless (A100, H100, B300)

- **App.** A container app: a Dockerfile and `container.yaml`, built by Runware from an upload of at most 64 files. Nothing is pushed to a public registry.
- **Settings.** `timeouts.requestSeconds: 900` (the default is 60), `maxWorkers: 1`, an idle timeout of 600 s, and no `fallbackGpuType`.
- **No GPU work before ready.** The server makes no CUDA or NVML call before its readiness probe answers, because readiness includes the first checkpoint write.
- **Requests.**
  - One request per suite part. The model-shaped GEMMs are the longest part, so they run as one request per model. Every request ends well inside 900 s, checked in the pilot.
  - Each part allocates its buffers inside its own request, because workers can be checkpointed between requests.
- **One GPU per session.** Every request reads the GPU UUID at its start and end. A session counts only if all its requests report the same UUID. Otherwise it is voided and run again.
- **Queue.** The launcher keeps one task queued ahead of the running one. Task records are kept for 1 hour from acceptance, so the whole session is never queued at once.
- **Results.** Each result is compressed float32 and must be under 32 MiB (Runware caps results at 64 MiB).
- **Watchdog.** A crash-looping worker is billed until stopped. The launcher stops the app when a worker fails readiness twice or no task advances for 20 minutes. It also stops the app at the end of every session, so the next session gets a new worker.
- **Pilot checks.**
  - NVML telemetry works inside Runware's sandbox.
  - The BabelStream binary runs.
  - The GPU names match, including H100 HBM3.
  - A worker has a whole GPU (full memory size, MIG off).
  - The B300 runs the pinned build.
- **If NVML is blocked there**, all Runware sessions move to RunPod. That costs about $88 more on RunPod, including B300 at RunPod's $9.29/h.

### RunPod (A100, H100, H200, B200, L4)

- **Pods.** One pod per session, on the cloud type in the device table.
- **Launcher.** New code that follows the pattern of the merged `runpod_tp_decode.py`:
  - it checks the balance before creating a pod
  - it uploads over SSH
  - a guard on the pod ends it 2 hours after creation, or 20 minutes after a finished run that was not fetched, and RunPod then terminates the pod
  - a `stopAt` time at 130 minutes is a backstop
  - the launcher deletes the pod once the files are local
- **Order.** B200 pods run first and L4 pods last, because the launcher creates a pod only when the balance covers its whole time limit. That limit is the 130-minute backstop, which is $19.48 for a B200 Secure pod.
- **Stock.** Community Cloud showed no H200, B200 or L4 stock from 2026-12-19 to 2026-12-21, so its three sessions run on Secure Cloud. H200 and B200 results then come from one provider, which is stated with them.
- **Repeated GPU.** A session ends at its first result when a counted session already measured its GPU.

### Vast.ai (fallback only)

It was not used.

## Budget

Each session was budgeted at 1.25 billed hours at the freeze. The pilots measured 1.11 hours for a full A100 session, with passes of about 20 minutes. H100 and B300 workers took 11 and 9 minutes to start, and their fp8 points add time, so their sessions project to about 1.45 and 1.57 hours. Revision 5 budgets 1.5 hours per session. The Runware cap was raised to $120 before any main session. If a pass takes longer than the pilots measured, the budget is redone before any further spend. The sweep is not cut to fit.

| Provider | Sessions | Base | With 30% contingency |
| --- | --- | --- | --- |
| Runware Serverless | A100 ×4, H100 ×4, B300 ×3, plus pilots | $89.83 | $116.78 (cap $120) |
| RunPod | A100, H100, H200 ×5, B200 ×5, L4 ×3, plus pilot | $96.80 | $125.84 |

**Revision 6 (2026-12-22).** Runware is done at $98.84. What is left, all on RunPod Secure Cloud:

| Sessions | Expected each | Expected |
| --- | --- | --- |
| B200 ×5 | $15.42 | $77.09 |
| H200 ×4 | $7.01 | $28.04 |
| A100 ×2 | $2.20 | $4.40 |
| L4 ×1 | $1.01 | $1.01 |
| Total | | $110.54, or $143.70 with 30% contingency |

The H200, A100 and L4 figures are the measured costs of counted sessions. The B200 figure is an estimate from the B300.

**Rates used** ($/GPU-hour, read 2026-12-19):
- **Runware:** A100 2.50, H100 3.95, B300 9.00.
- **RunPod Secure Cloud:** A100 2.19, H100 4.39, H200 5.29, B200 8.99, B300 9.29, L4 0.69.
- **RunPod Community Cloud:** H200 3.59, B200 5.98, L4 0.44.

**Pilots:**
- Runware: $9.84 by Runware's usage ledger on 2026-12-19. That is an A100 start that crash-looped ($0.81), two A100 smoke sessions ($1.18), a full A100 session ($2.74), and B300 and H100 smoke sessions ($3.62 and $1.43). A second B300 smoke session checks the graph probe ($3.60).
- RunPod: an L4 hour plus a 15-minute B200 check ($2.94).

**Notes:**
- **Runware launcher bounds.** A session is capped at 1.95 hours. Its hard billing bound is 2.3 hours, which adds the task in flight and the stop. That is $5.75 for an A100, $9.08 for an H100 and $20.70 for a B300. All planned sessions together are bounded by $121.42, or $156.95 with each device's extra session. These are bounds. The estimate is $89.83.
- **Runware spend cap.** `launch_runware.py run` requires `--min-balance`. It starts no session whose bound could take the balance below that floor. Each launcher in a parallel group checks the bounds of the whole group. Groups that overlap in time start only when all their bounds together fit above the floor.
- The $30.17 between the Runware estimate and the cap covers each device's extra Runware session: $2.77 for an A100, $5.73 for an H100 and $14.13 for a B300, $22.63 in all.

## Steps

1. Write the suite, the prediction code, the analysis code and both launchers, with tests that run on the Mac.
2. A second independent review of the code.
3. Freeze the plan, the code, the registry predictions and V4's rules.
4. Pilots on Runware and RunPod ($2.94). The Runware cap was $93.26, then $120 after the budget was redone from the pilots.
5. If the pilots change anything, a new freeze. Then the main sessions, each device's Runware sessions as one parallel group. If the pilot's timings push the estimate past the cap, the budget is redone first.
6. Analysis, then V4.
7. One PR with A and C.

## Limits

- **No clock control.** Cloud GPUs cannot have their clocks or power limits locked. Clocks, power limits and throttle reasons are recorded with every result.
- **η depends on the libraries.** The measured η is a property of the device together with its cuBLAS version, so it is reported with the versions.
- **Different machines.** C's GPUs are not the machines InferenceX used. V4 tests how far inputs measured elsewhere apply to them.
- **No serving data for A100, B300 and L4.** They inform questions 1 to 4 only.
- **Runware hosts.** Runware does not let a user pick the host. Sessions that run at the same time get different GPUs, which may share a host. A GPU repeated across groups is detected by its hashed UUID.
- **SDPA decode.** Decode attention is measured through SDPA. Serving engines use other decode kernels.
