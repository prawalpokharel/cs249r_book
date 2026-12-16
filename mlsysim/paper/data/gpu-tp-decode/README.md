# Tensor-parallel decode: measured latency, collectives, and board energy

This test measures decode inter-token latency (ITL) and GPU-board energy of
single-node tensor-parallel (TP) serving at several TP degrees. It also measures
the AllReduce on its own, and compares both with MLSys·im predictions written
before any run.

It tests the account in the paper's Benchmark 2b that "a fixed per-step cost, such
as tensor-parallel collectives and runtime overhead, fits this pattern better than
a constant fraction of peak bandwidth." That account rests on published NIM
measurements from different releases and precisions, which cannot separate the two.

**In short** (added on 2026-12-16, after all runs):

- A fixed cost per step fits 24 of the 27 combinations of GPU type, model and batch
  size. In the main one (Llama-3.1-70B on 8 H100 GPUs, batch 1) it is 5.5 ms of an
  11.5 ms step.
- Collectives are a median 25% of the extra time that TP adds, so they do not explain
  most of it. This test cannot say how much of the rest is host time.
- MLSys·im's fullest prediction (P2) is too low, by a median factor of 1.62 on one GPU
  and 3.25 on eight.

`../gpu-tp-followup/` is a second test, which measures the host time.

Everything else above "Results" was written before any run, including the pilot. The
exceptions are the dated changes under "Changes after the pilot", the lines in Design,
Files and Limits that name the later platforms, the first Placement rule under Design
(reworded with change 1), the notes on the summaries and on the missing raw
data under Files, and the section on how to check this folder. None of changes 3 to 7 was
committed before the last run, so the repository history does not date them.
`plan.json`, `predictions.csv`, and `../../scripts/analyze_tp_decode.py` were
committed first. Every run manifest records the plan's SHA-256, and the analysis
refuses runs measured under another plan.

## How to check this folder

From `mlsysim/`, with the repository's Python environment:

```bash
python paper/scripts/predict_tp_decode.py --check
python paper/scripts/analyze_tp_decode.py --check
python -m pytest tests/test_tp_decode.py tests/test_tp_decode_runpod.py tests/test_tp_decode_vast.py
```

The second command needs each run's `trials.jsonl`, which is not in this repository (see
Files). Without them it says so and changes nothing. The manifests here have each
file's SHA-256.

## What MLSys·im says about TP decode

| Where | Treatment |
| --- | --- |
| `ServingModel` | No TP input. Its docstring excludes tensor-parallel collectives. |
| `DecodeBoundModel(tp_size=k)` | Weights and FLOPs divided by k, no communication. |
| `DistributedModel` (training) | Ring AllReduces over `intra_node_bw` with the NVLink latency, 2 per layer forward. |
| Book scenarios `TensorParallelSpeedupScenario` and `Llama3_70B_ReplicaDecodeBudget` | Compute divided by k plus two AllReduces per layer, no overlap. The AllReduce time, the 85 ms step, and its 40/24/12/12/12 shares are scenario assumptions. |

`predictions.csv` gives these predictions per configuration (TP degree k, batch B,
L layers, hidden size h):

- **P0**, the floor Benchmark 2b uses: `DecodeBoundModel(tp_size=k).memory_time`,
  which is weights / (k x memory bandwidth).
- **P0 adjusted**: (weights - embedding table + KV cache) / (k x memory bandwidth).
  Decode reads only B rows of the embedding table, and P0 leaves out the KV cache.
- **P1**: `ServingModel`'s decode step with compute and memory divided by k. It is
  the package's decode-step helper at the mean context length (prompt + output / 2
  = 384) and efficiency 0.5, the values the earlier GPU energy tests declared. At
  k = 1 it equals `ServingModel(...).itl`.
- **P2**: P1 plus `TP_ALLREDUCES_PER_LAYER_FORWARD` x L ring AllReduces of B x h fp16
  values from `calc_ring_allreduce_time`. It uses the accelerator's one-way NVLink
  rate (equal to the DGX nodes' `intra_node_bw`) and its NVLink latency (500 ns), with
  no overlap. No solver computes this for serving. It is this test's composition of
  the package's own TP ingredients.
- **Eager arm**: P1 and P2 add one `KERNEL_LAUNCH_LATENCY_US` (15 µs) per layer.
  `engine/calibration.py` leaves the eager tax to the caller, and this is the
  smallest per-layer value consistent with that constant.

Energy per output token is predicted for the k boards at rated TDP x k x P2 / B, and
by `Engine.solve`'s proportional rule over P2. `predictions.provenance.json` records
the package commit, the script hash, and the rule's fractions.

## Questions

1. **Fixed cost or constant fraction.** As TP grows, does ITL minus the floor stay
   about constant in milliseconds, or shrink with the floor?
2. **Mechanism.** How much of the TP overhead do collectives account for?
3. **Model error.** How far are P0, P1, and P2 from the measured step, and does the
   error grow with TP?
4. **Energy.** How does board energy per output token change with TP, and do TDP x k
   x P2 and the proportional rule track that change?
5. **Book scenario.** The measured 70B step at TP = 8 and batch 1 on H100, with CUDA
   graphs and in eager mode, and its kernel shares, next to
   `Llama3_70B_ReplicaDecodeBudget`. That scenario models Llama-2-70B, which has a
   32,000-token vocabulary. The intervals map as GEMM to GEMM, attention to
   attention, AllReduce to collective, element-wise to other, and launch to the time
   outside kernels.
6. **Collective implementation.** With vLLM's custom AllReduce switched off, does ITL
   change by what the measured per-collective difference predicts?

The primary cell is 70B, H100, batch 1, the configuration of Benchmark 2b. The other
cells are reported the same way and are descriptive. The answers are reported
whichever way they go.

## Design

### Hardware and models

- **Devices.** Modal 8-GPU nodes: H100 SXM (`H100!:8`), H200 (`H200:8`), and
  A100-SXM4-80GB (`A100-80GB:8`). H100 and H200 share NVLink 4 and differ in memory
  bandwidth. The A100 changes both. The runner refuses a node unless all 8 GPUs
  report the plan's name, and records `nvidia-smi topo -m`. Changes 3, 5 and 6 below
  move the declared runs to RunPod pods (H200 and A100) and Vast.ai instances (H100)
  of the same three GPU types.
- **Models.** All fp16, with pinned revisions and every shard checked by SHA-256
  before any GPU starts:
  - Llama-3.1-8B and Llama-2-13B, the same weights as the earlier tests;
  - Llama-3.1-70B, with the mirror documented in `plan.json`.
- **TP degrees.** 1, 2, 4 and 8 for 8B and 13B, and 2, 4 and 8 for 70B, on every
  device. On 80 GB boards, 70B at TP = 2 runs at 0.95 memory utilization and batches
  1 and 16 only. 70B does not fit at TP = 1.

### Placement and order

- TP = k uses k GPUs of one node: GPUs 0..k-1 ("low") or 8-k..7 ("high") in PCI bus
  order, the order NVML uses. Each engine checks its first GPU's CUDA UUID against
  NVML. Every TP comparison is within one node, and the two placements put TP = 1 on
  different boards.
- Repeats 1 to 4 of a (device, model) use (order, placement) = (up, low), (down,
  high), (down, low), (up, high). "Down" reverses the order of TP degrees, arms and
  batches.
- Every (device, model) gets two containers, except the primary cell's (H100, 70B),
  which gets four. That makes 20 containers.

### Workload and arms

- **Workload.** vLLM 0.6.4.post1 offline engine, with random prompt tokens (seed
  2208), 128 prompt and 512 output tokens, greedy decoding and `ignore_eos`. Batches
  1, 16 and 64, with all requests of a batch submitted together. Prefix caching and
  chunked prefill are off, and the multiprocessing executor is used for TP > 1.
- **Arms.**
  - `default`: CUDA graphs. vLLM uses its custom AllReduce where it supports the
    GPUs. Every degree and batch.
  - `nccl`: custom AllReduce off. The smallest and largest degree above 1, batches 1
    and 64.
  - `eager`: no CUDA graphs. 70B at TP = 8, batch 1, every device.
  - That makes 134 configurations.

### Trials

- Each configuration has 1 warm-up and 5 measured trials. As in `../gpu-energy/`,
  each trial has three phases:
  - an idle phase (5 s);
  - repeated one-token generations for at least 5 s;
  - repeated full generations for at least 5 s.
- One decode step is (generation - one-token generation) / (output tokens - 1), in
  time and in energy. This is ITL with TTFT taken out.
- Energy is the sum of the cumulative counters of the k engine GPUs, read at each
  phase boundary with clocks, temperature and clock-event reasons.
- Board power is polled every 0.1 s as a cross-check. vLLM's request timestamps give
  a second ITL estimate.

### Checks in every container

- **Boards.** Before any engine, each of the 8 boards' idle power (from its energy
  counter), its enforced power limit, and its HBM read bandwidth (`sum()` over a 4 GiB
  fp16 tensor).
- **Host.** The CPU model and a fixed single-thread Python loop, because vLLM
  schedules every decode step on the host.
- **Engine integrity.** The KV cache must hold the whole batch. The scheduler's
  preemption counter must not move during a trial. Every output must have 512 tokens.
  The engine records whether its custom AllReduce is on.

### Collectives benchmark

For each TP degree above 1, run in fresh processes on the engine's GPUs with
`NCCL_DEBUG=INFO`, whose transport lines are kept:

- vLLM's `tensor_model_parallel_all_reduce`, captured in a CUDA graph through vLLM's
  `graph_capture()` the way decode calls it. Once with the custom AllReduce allowed,
  once with it off.
- Eager NCCL through `torch.distributed`:
  - the same AllReduce;
  - the logits gather each step does outside the graph (B x vocab / k values per rank
    to rank 0);
  - a 256 MiB AllReduce, for bus bandwidth.
- Messages of B x h fp16 values for B = 1, 16 and 64. 100 operations per graph, 3 warm
  replays and 20 timed replays. The analysis uses the slowest rank.

### Kernel profile

- Each default-arm and eager-arm engine profiles two generations per batch (1 and
  64), of 1 and 33 output tokens, after its timed trials.
- Per-step kernel time by category (GEMM, attention, collective, other) is the
  difference between the two traces over 32 steps, on every rank. This works with
  and without CUDA graphs.
- With CUDA graphs, each graph launch is also parsed as one step. That gives the
  kernels inside the graph, the idle time inside it, and the kernels and gap between
  graphs.
- Profiling slows the host. Host-time shares from a profile are used only when its
  per-step wall time is within 10% of the timed ITL.

## Analysis (declared)

Per configuration and run, the decode step is the mean over measured trials, with a
95% t interval. Across runs: their mean, every run's value, and a flag when runs
differ by more than 5%. Energy per output token is the decode energy of the k boards
divided by the batch.

- **Q1.** Done per (device, model, batch) of the default arm, on TP degrees above 1
  (so that every point has the same kinds of costs), and separately for each run.
  - r(k) = ITL(k) - floor(k).
  - Two fits, both by least squares on relative error with f <= 1 (no faster than
    peak bandwidth): the proportional fit ITL = floor / f and the fixed-cost fit
    ITL = a + floor / f.
  - Three or more degrees:
    - **constant fraction** if the proportional fit is within 5% at every degree;
    - **fixed per-step cost** if it is not, the fixed-cost fit is, and a > 0 with its
      bootstrap 95% interval above 0;
    - otherwise **neither**.
  - Two degrees: r(kmax) / r(kmin). A constant fraction gives kmin / kmax, and a fixed
    cost gives 1.
    - **Closer to fixed** if the 95% interval lies above the midpoint of the two.
    - **Closer to constant fraction** if it lies below.
    - Otherwise **undetermined**.
  - A cell's verdict is the runs' common verdict, or **undetermined** when they differ.
  - Bootstrap: 2,000 resamples of the measured trials within each run, seed 2208.
  - P0 is the primary floor because Benchmark 2b uses it. The same rules are applied
    to two sensitivity floors:
    - P0 adjusted;
    - P0 scaled to the mean measured read bandwidth of the engine's boards.
  - Descriptive, over every degree including 1: ITL = H + C(k) + S / k. Here C(k) is
    (2L + 1) graph-captured AllReduces plus one logits gather from the benchmark, and H
    and S are fitted by relative least squares.
- **Q2.** The TP overhead is X(k) = ITL(k) - ITL(k0) x k0 / k, with k0 the smallest
  degree measured.
  - When the k0 profile meets the fidelity rule, also X'(k) = ITL(k) - [H0 + (ITL(k0) -
    H0) x k0 / k]. Here H0 is the k0 step's time outside kernels, which does not shrink
    with k.
  - Collectives' share, from the traces: [C(k) - C(k0) x k0 / k] / X, with C the
    driver rank's collective kernel time per step (inside and outside the graph).
  - The same share from the benchmark is a second estimate.
- **Q3.** Measured over P0, P0 adjusted, P1, and P2 for every configuration.
- **Q4.** Energy per token at each degree over the smallest degree's, by the meter, by
  TDP x k x P2, and by the proportional rule. The degree with the least energy per
  token by each.
- **Q5.** The numbers, without a verdict.
- **Q6.** ITL(nccl) - ITL(default), against (2L + 1) x (t_nccl - t_custom).
- **Descriptive.** Achieved GEMM bandwidth per degree: layer weights per GPU / GEMM
  time inside the graph. Small shards may run below the bandwidth of large ones,
  which looks like a fixed cost but is neither collectives nor host time.
- **Checks.**
  - 8B at TP = 1 against the same configurations in `../gpu-energy-workloads/` (same
    GPU type, other boards). That test ran `max_num_seqs` 16 and `max_model_len`
    2560, against 64 and 1024 here. Both run TP = 1 in one process.
  - vLLM's request-timestamp ITL against the difference method.
  - The share of trials with a power or thermal slowdown reason.
  - Every board's read bandwidth, idle power, and power limit.
  - The CPU loop time per container.

## Exclusions and failures (declared)

- A trial fails if an output has the wrong length, the preemption counter moved, or
  the engine raised an error. Failed trials are recorded and not analyzed.
- A configuration with fewer than 4 good trials in a run is not used from that run.
- An engine that does not start records its configurations as failed.
- A container lost to the infrastructure is run once more under the same plan, and
  every attempt is listed.
- Each engine process is stopped after 45 minutes (about 15 expected) to protect the
  budget. Its unfinished configurations are recorded as failed.
- Trials with a slowdown reason stay in the analysis, and `consistency.csv` counts them.

The pilot (`pilot-plan.json`, `pilot-runs/`) checks the harness on all three device
types: H100 with 8B at every degree and 70B at TP 2 and 8 at batch 16 (the primary
cell is left out), and H200 and A100 with 8B at TP 2, 4 and 8. `pilot_gates` in that
file lists what it must show before the declared runs start. Its numbers are not
used. Any change made after it is listed below.

## Changes after the pilot

1. First 8B pilot (H100, H200, A100), 2026-11-22: every engine and the custom
   AllReduce benchmark failed to start, because the runner passed GPUs to
   `CUDA_VISIBLE_DEVICES` by UUID and vLLM 0.6.4 parses that variable as integers
   (`platforms/cuda.py`, `custom_all_reduce.py`). The runner now passes indices in
   PCI bus order, and each engine checks its first GPU's UUID. The runner also prints
   an engine's start error in the log, and records the CPU fields a sandbox exposes
   when `/proc/cpuinfo` has no model name. The plan's placement note was reworded to
   match. No rule, prediction, or configuration changed.
2. Second pilot (H100 8B and 70B, H200 8B, A100 8B), 2026-11-22: every gate in
   `pilot-plan.json` passed. Custom AllReduce was on at TP 2, 4, and 8 on all three
   devices. NCCL used P2P (CUMEM) and NVLS. The 256 MiB AllReduce reached 297 to 437 GB/s
   of bus bandwidth. 70B at TP = 2 on H100 started at 0.95 utilization with room for
   39,616 KV tokens, enough for batch 16 and not for batch 64, as declared. Two changes
   followed:
   - The NCCL-only collectives variant once failed to bind its rendezvous port
     (`EADDRINUSE`) on H200 at TP = 4. `tp_collectives.py` now tries up to three ports
     and records failed attempts.
   - The traces showed that vLLM 0.6.4's asynchronous output processing runs one
     decode step after the last token of every generation. A 1-token generation has
     1 CUDA-graph step and a 33-token generation has 33. Every timed and profiled
     decode step here is a difference between two generations, so the extra step
     cancels. The pilot gate now checks that difference (32 steps), and the plan's
     wording of that gate was updated. That step does sit inside the one-token
     generations, so a prefill time measured this way would include it. This test
     reports no prefill times.

   No rule, prediction, or configuration changed.
3. Platform change, 2026-12-09, written before any run on a new platform. The
   declared run started on Modal on 2026-11-22 and stopped on 2026-11-23 when the
   workspace ran out of funds. Two of its 20 containers had finished, both H200 with
   Llama-3.1-8B, and I looked at their results before this change. The primary cell
   had not run. All 20 declared runs now run again on RunPod with the same plan,
   predictions, runner and analysis. Every run of one GPU type is on one platform,
   because host time is part of what this test measures. What differs:
   - **Platform.** RunPod Secure Cloud pods with 8 GPUs, requested by the name NVML
     reports (`devices.<key>.expected_name` in `plan.json`). A pod is a Docker
     container without gVisor. It gets the CPU cores and memory its host gives an
     8-GPU pod, where the Modal containers reserved 32 cores and 128 GiB. The manifest
     records each pod's CPUs. The launcher's record of the pod has its memory. While
     the runner works, the launcher asks the pod for its state over SSH once every
     60 seconds.
   - **The two Modal runs** are kept out of `runs/`, the only folder the analysis
     reads, so they are never pooled with RunPod runs. I report them in a table of
     their own and no verdict uses them, because the sandbox is part of the host time
     this test measures.
   - **Environment.** Each pod builds Python 3.11.18 with the packages in
     `runpod-requirements.txt`. These are the versions the two Modal manifests
     recorded, vLLM 0.6.4.post1 and PyTorch 2.5.1+cu124 among them. The runner starts
     only if the installed packages equal that file. The kernel, C library and NVIDIA
     driver are the pod's, and each manifest records them.
   - **Weights.** Each pod downloads the pinned revisions and checks every shard's
     SHA-256 before the runner starts. On Modal the same check ran once on a volume.
   - **Pilot.** Before the first declared run of a GPU type, the pilot runs that
     type's configurations in `pilot-plan.json` on the new platform, and every gate
     in that file has to pass. Its numbers are not used.
   - **Order.** Pods of one GPU type run one at a time. Pods of two GPU types may run at
     the same time on separate machines. The primary cell's four runs go first when
     RunPod has 8-GPU H100 pods in stock. When a type is out of stock, I run a type that
     is in stock, and Results lists the order that was run. Results may be reported in
     stages. Each stage names the declared cells it covers and the cells not yet run,
     and a cell is reported once all of its declared runs have been attempted.
   - **Lost pods.** A pod that ends before the runner starts (no SSH, a failed
     environment build or download) made no measurement and is not an attempt. The
     launcher deletes a pod 300 minutes after its setup starts for the first two H200
     runs and 150 minutes for later runs, so the prepaid balance covers two pods at
     once. The Modal containers' limit was 300 minutes for the runner alone. The
     launcher writes a record of each pod next to its run folder
     (`runs/<run>.pod.json`), with its data center, times and exit code.

   No rule, prediction, or configuration changed.
4. Analysis fix, 2026-12-09, after 8 RunPod runs had finished. When I ran
   `analyze_tp_decode.py` on them, it stopped at the TP = 1 check against
   `../gpu-energy-workloads/`. It read a column named `measured_ms_per_unit`, and that
   summary has `measured_s_per_unit` in seconds. The script now reads that column and
   converts it to milliseconds, and a test covers the check with the committed
   summary. The fix touches only that check. I saw the interim answers to the other
   questions from the same run of the script. No rule, prediction, or configuration
   changed.
5. H100 platform, 2026-12-09, written before any H100 run. RunPod had no 8-GPU H100
   pod in stock all day, and gpu.ai had none either. Vast.ai listed one verified
   machine with 8 H100 SXM GPUs: machine 160176 in Taiwan, with a Xeon Platinum 8462Y+
   and NVIDIA driver 595.112.13. All H100 runs, the pilot included, run on that one
   machine, so every H100 run has the same host. What differs from change 3:
   - **Platform.** Each run gets a new Vast.ai instance on that machine. An instance is
     a Docker container with the 8 GPUs, its own 300 GB disk and the image the RunPod
     pods used, with Vast.ai's SSH setup added when it starts. `vast_tp_decode.py`
     creates it, copies the same files to it and starts the same `pod-run` command of
     `runpod_tp_decode.py`. So the environment, the weight check and the runner are
     the ones the RunPod pods used. The instance is deleted after its run. A one-GPU
     rehearsal on another Vast.ai machine checks this path first and measures nothing.
   - **Guard.** A guard on the instance deletes it at the time limit with the key
     Vast.ai gives each instance. If deleting is refused, the guard stops the instance.
   - **Records.** The launcher writes `runs/<run>.vast.json` next to each run folder,
     with the machine, its hourly price and the instance's times.
   - **Lost instances.** The rule for lost pods applies to instances. If someone else
     rents the machine before the H100 runs are done, I wait for it. If it does not
     come back, I report the H100 runs done so far as a stage. No H100 run moves to
     another machine without a new change here.

   No rule, prediction, or configuration changed.
6. H100 machine, 2026-12-10, written before any run on the new machine. After
   `h100-llama31-8b-20261210T041005Z-1` finished, machine 160176 stopped being offered
   for rent, and about eight hours later it was still not offered. Five of the eight
   H100 runs were done. The last three (8B repeat 2, 13B repeats 1 and 2) run on Vast.ai
   machine 160308. Vast.ai lists it under the same host account as 160176, in Taiwan, with
   the same CPU model (Xeon Platinum 8462Y+) and 96 cores, the same
   memory, NVIDIA driver 595.112.13, and the same hourly price. Vast.ai lists it as
   unverified. Everything else in change 5 applies. There is no new pilot, because the
   platform, provider, image and files are the same. Each run's manifest records the
   checks the pilot gates use, and Results gives them for these runs. The H100 8B cell
   has one run on each machine.

   No rule, prediction, or configuration changed.
7. Analysis fixes, 2026-12-10, after the results. Checking the results turned up three
   faults in `analyze_tp_decode.py` and two gaps in its output:
   - Q6 compared the two arms only above the smallest degree. For 70B the smallest
     degree is TP = 2, which has an nccl arm, so 4 of the 34 nccl configurations were
     left out. The script now includes them. Before this fix, Q6 had 30 points with a
     median of 0.75 (0.54 to 1.32).
   - With `--data .`, a path with no parent part, the script did not find
     `../gpu-energy-workloads/` and skipped that check without a message. It now
     resolves the path, and it reports the check as skipped when that summary is
     missing. The results here came from an absolute path.
   - The NCCL transport list counted NVLS on A100 from the line "NVLS multicast
     support is not available". It now skips that line, and A100 shows P2P/CUMEM
     alone. The pilot gate passed either way. Change 2's "NCCL used P2P (CUMEM) and
     NVLS" is true for H100 and H200 only.
   - `tp_scaling.csv` now gives each run's bootstrap interval for a and for
     r(kmax) / r(kmin). The verdicts already used these intervals.
   - The per-run columns in `tp_scaling.csv` now have six significant digits, so the
     Q1 table can be rounded from them.
   - Change 2's 297 to 437 GB/s is for H100 and H200, and its top is 438 GB/s. The A100
     pilot reached 167 to 198 GB/s, above its gate of 120 GB/s.

   Tests cover the three faults. No verdict, rule, prediction, or configuration
   changed.

## Files

- `plan.json`, `pilot-plan.json`: the declared plans.
- `predictions.csv`, `predictions.provenance.json`: MLSys·im's predictions, written
  before any run by `../../scripts/predict_tp_decode.py`.
- `runs/<run>/manifest.json`: one per container. It records:
  - the GPUs, topology and environment;
  - the board and CPU checks;
  - the collectives benchmark with its NCCL transport lines;
  - every engine's settings and profile summary;
  - the SHA-256 of the run's `trials.jsonl`.

  The trials files (21 MB) and the raw profiler traces (18 GB) are not in this
  repository. Two runs have no raw traces (Results, "Raw traces").
- `runs/<run>.pod.json`: one per RunPod pod, written by the launcher.
- `runs/<run>.vast.json`: one per Vast.ai instance, written by `vast_tp_decode.py`.
- `runpod-requirements.txt`: the Python packages of every RunPod pod and Vast.ai
  instance.
- Summaries from `../../scripts/analyze_tp_decode.py`: `summary.csv`,
  `tp_scaling.csv`, `overhead.csv`, `collectives.csv`, `energy_choice.csv`,
  `profile.csv` and `consistency.csv`.
  - In `tp_scaling.csv`, the `*_by_run` columns give each run's fit and bootstrap
    interval, which the verdicts use. The `mean_of_runs_*` columns refit the mean over
    runs without a bootstrap. They have no interval, so their verdict can never be
    fixed per-step cost or closer to fixed, and no result uses them.
  - In `overhead.csv`, a row with `tp` equal to `k0` has Q6 columns only.

Scripts:
- `measure_tp_decode.py` (runner);
- `tp_collectives.py` and `tp_profile.py`;
- `runpod_tp_decode.py` (launcher), `vast_tp_decode.py` (the H100 launcher) and
  `modal_tp_decode.py` (the launcher of the November Modal pilots and of the 20 Modal
  containers);
- `predict_tp_decode.py` and `analyze_tp_decode.py`.

`measure_gpu_energy.py` and `gpu_energy_protocol.py` are imported and left unchanged.

## Limits

- One engine, vLLM 0.6.4.post1. Other runtimes may have smaller per-step costs.
- One node with NVLink and NVSwitch. No multi-node TP.
- fp16, 128-token prompts, 512 output tokens.
- GPU boards only.
- vLLM's TP workers synchronize through shared memory and the host, so host time
  depends on the platform. RunPod pods and Vast.ai instances are Docker containers.
  Modal runs containers in gVisor, which adds cost to system calls. The CPU check
  shows how hosts differ, but this test cannot remove a platform's share of host time.
- RunPod and Modal do not expose the host machine. The runs of a configuration there
  are known to be different containers, and nothing more is known about their
  machines. The H100 runs on Vast.ai name two machines of one provider (change 6).

## Results

Written 2026-12-10, after the last declared run. All 20 declared runs finished, and
all 134 configurations were measured. The analysis excluded no run, trial or
configuration in `runs/`.
The numbers come from `analyze_tp_decode.py` on `runs/`, and its summaries are in this
folder.

In more detail than at the top:

- Over the TP degrees above 1, 24 of the 27 cells get the verdict fixed per-step cost
  on P0, two more get closer to fixed, and one gets neither. In the primary cell the
  fixed cost is 5.5 ms of an 11.5 ms step.
- Collectives account for a median 25% of the TP overhead in the traces and 18% in
  the benchmark. The trace shares vary widely between runs.
- P2 underestimates the step by a median factor of 1.62 at TP 1 and 3.25 at TP 8. In
  the primary cell it predicts 6.40 ms against a measured 11.50 ms.

### Runs

The H200 and A100 pilots ran on RunPod and the H100 pilot ran on Vast.ai machine
160176. Every gate in `pilot-plan.json` passed on all three. A one-GPU rehearsal on
RunPod (H200) and one on Vast.ai (an A10 machine) checked each launcher first. The
declared runs, in the order they started:

| Run | Platform | Start (UTC) | Minutes | Trials ok |
| --- | --- | --- | --- | --- |
| `h200-llama31-8b-20261209T142450Z-1` | RunPod EUR-IS-4 | 12-09 14:24 | 58 | 96 of 96 |
| `h200-llama31-8b-20261209T142450Z-2` | RunPod EUR-IS-4 | 12-09 15:23 | 45 | 96 of 96 |
| `h200-llama2-13b-20261209T160824Z-1` | RunPod EUR-IS-4 | 12-09 16:08 | 59 | 96 of 96 |
| `a100-llama31-8b-20261209T161453Z-1` | RunPod US-MO-1 | 12-09 16:14 | 44 | 96 of 96 |
| `a100-llama31-8b-20261209T161453Z-2` | RunPod US-MO-1 | 12-09 16:58 | 44 | 96 of 96 |
| `h200-llama2-13b-20261209T160824Z-2` | RunPod EUR-IS-4 | 12-09 17:07 | 72 | 96 of 96 |
| `a100-llama2-13b-20261209T161453Z-1` | RunPod US-MO-1 | 12-09 17:42 | 49 | 96 of 96 |
| `h200-llama31-70b-20261209T160824Z-1` | RunPod EUR-IS-4 | 12-09 18:19 | 51 | lost pod |
| `a100-llama2-13b-20261209T161453Z-2` | RunPod US-MO-1 | 12-09 18:31 | 49 | 96 of 96 |
| `h200-llama31-70b-20261209T191832Z-1` | RunPod EUR-IS-4 | 12-09 19:18 | 88 | 84 of 84 |
| `a100-llama31-70b-20261209T161453Z-1` | RunPod US-MO-1 | 12-09 19:20 | 76 | 72 of 72 |
| `a100-llama31-70b-20261209T161453Z-2` | RunPod US-MO-1 | 12-09 20:36 | 75 | 72 of 72 |
| `h200-llama31-70b-20261209T191832Z-2` | RunPod EUR-IS-4 | 12-09 20:46 | 70 | 84 of 84 |
| `h100-llama31-70b-20261209T230011Z-1` | Vast.ai 160176 | 12-09 23:00 | 74 | 72 of 72 |
| `h100-llama31-70b-20261210T001610Z-2` | Vast.ai 160176 | 12-10 00:16 | 82 | 72 of 72 |
| `h100-llama31-70b-20261210T001610Z-3` | Vast.ai 160176 | 12-10 01:37 | 77 | 72 of 72 |
| `h100-llama31-70b-20261210T001610Z-4` | Vast.ai 160176 | 12-10 02:54 | 75 | 72 of 72 |
| `h100-llama31-8b-20261210T041005Z-1` | Vast.ai 160176 | 12-10 04:10 | 59 | 96 of 96 |
| `h100-llama31-8b-20261210T132310Z-2` | Vast.ai 160308 | 12-10 13:23 | 52 | 96 of 96 |
| `h100-llama2-13b-20261210T141452Z-1` | Vast.ai 160308 | 12-10 14:14 | 49 | 96 of 96 |
| `h100-llama2-13b-20261210T150411Z-2` | Vast.ai 160308 | 12-10 15:04 | 49 | 96 of 96 |

Minutes run from the creation of the pod or instance to its deletion, and include the
environment build and the weight download. Every runner exited with code 0. Trials
count the warm-up trials.

- **Lost pod.** The first H200 70B pod was still installing packages after 50
  minutes. The other H200 pods built their environments in 5 to 29 minutes. I stopped
  its launcher, which deleted the pod.
  The runner never started, so under change 3 it is not an attempt. Both H200 70B runs
  then ran on new pods.
- **Raw traces.** The launcher copies a run's `manifest.json` and `trials.jsonl` first,
  then its raw profiler traces. For `h100-llama31-70b-20261209T230011Z-1` the 1.6 GB
  trace copy from Taiwan did not finish within the 10-minute copy limit. For
  `h100-llama31-8b-20261210T041005Z-1` the connection was reset on both tries. These
  two runs have no raw traces, because the traces were deleted with the instances.
  The analysis reads only the manifests and trials files, and each manifest has its
  engines' profile summaries, so no number here depends on the raw traces.
- **H100 restarts.** Both copy failures stopped the H100 launcher, which it does when
  any copy fails. I started it again for the runs not yet made, with the same plan
  and the same order and placement per repeat. From the second 70B run on, the copy
  limit was 30 minutes. After the 8B stop, each remaining run had its own launcher
  call. The 8B stop deleted its instance at 05:09 UTC. When I started the next run at
  06:25 UTC, machine 160176 was no longer offered (change 6). The launcher checked again
  from 07:34 to 13:20 UTC, with gaps, and did not find it.
- **Second H100 machine.** The last three H100 runs ran on machine 160308 (change 6).
  They pass every pilot gate that applies to 8B and 13B. The custom AllReduce is on at
  TP 2, 4 and 8. NCCL uses P2P and NVLS. The 256 MiB AllReduce reaches 302 to 421 GB/s
  of bus bandwidth, against a gate of 180 GB/s (40% of 450 GB/s). Every profile has 32
  graph steps between its two traces. The two machines had different IP addresses,
  which I removed from the `.vast.json` records. The two runs of the H100 8B cell, one on
  each machine, differ by up to 4.0% in a configuration, close to the largest run spread
  in the test (Checks).
- **Interim looks.** Change 4 records a look at 8 runs. On 2026-12-09, before any
  declared H100 measurement, I also ran the analysis on the 12 finished H200 and A100
  runs, and used its `summary.csv` for separate predictions of the H100 step times, which
  are not part of this test. No rule, prediction, or configuration changed after either
  look.

### Q1. Fixed cost or constant fraction

Verdicts on the primary floor P0. Every run gave the same verdict in every cell, so no
cell is undetermined. Each entry gives the fixed-cost fit's a in ms over the runs, and
in parentheses a as a share of the step at TP = 8.

| Device | Model | Batch 1 | Batch 16 | Batch 64 |
| --- | --- | --- | --- | --- |
| H100 | 8B | fixed, 2.65 to 2.74 (78 to 80%) | fixed, 3.51 to 3.57 (83 to 84%) | fixed, 5.76 to 5.93 (89 to 90%) |
| H100 | 13B | fixed, 3.24 to 3.28 (74%) | fixed, 4.25 (77%) | fixed, 6.42 to 6.63 (78%) |
| H100 | 70B | fixed, 5.47 to 5.54 (48%) | fixed, 8.22 to 8.28 (59%) | closer to fixed |
| H200 | 8B | fixed, 2.93 to 3.02 (85 to 86%) | fixed, 3.80 to 3.85 (89%) | fixed, 6.01 to 6.15 (91 to 92%) |
| H200 | 13B | fixed, 3.64 to 3.71 (82 to 83%) | fixed, 4.70 to 4.76 (84%) | fixed, 7.02 to 7.08 (85%) |
| H200 | 70B | fixed, 5.83 to 5.98 (58 to 59%) | fixed, 8.39 to 8.45 (68 to 69%) | fixed, 10.82 to 11.05 (73%) |
| A100 | 8B | fixed, 3.44 to 3.47 (75%) | neither, 5.27 to 5.36 (81%) | fixed, 8.26 to 8.33 (89%) |
| A100 | 13B | fixed, 4.02 to 4.08 (67%) | fixed, 6.11 to 6.19 (73%) | fixed, 9.27 to 9.33 (74%) |
| A100 | 70B | fixed, 6.66 to 6.84 (39 to 40%) | fixed, 12.42 to 12.83 (56 to 57%) | closer to fixed |

- 70B at batch 64 on H100 and A100 has two degrees (4 and 8), so its verdict is the
  two-degree rule. r(8) / r(4) is 0.95 to 0.97 on H100 and 0.86 to 0.89 on A100,
  against a midpoint of 0.75.
- A100 8B at batch 16 is neither. The proportional fit misses by 53 to 54% and the
  fixed-cost fit by 5.8 to 6.0%, just past the 5% rule.
- P0 adjusted gives the same verdict as P0 in every cell. P0 scaled to the measured
  read bandwidth gives neither for H200 70B at all three batches and for H200 8B at
  batch 64. The other cells keep their verdicts.
- The descriptive fit ITL = H + C(k) + S / k is within 5% of every measured step in
  the 25 cells with three or more degrees. At batch 1, H is 2.5 to 3.0 ms for 8B, 2.8
  to 3.3 ms for 13B and 4.6 to 5.4 ms for 70B.
- a and H are fitted terms. Neither is host time. In the primary cell most of the TP
  overhead is GPU kernel time (Q2), and part of it is GEMMs that run at lower
  bandwidth on smaller shards ("GEMM bandwidth" below). a also grows with batch, for
  example about 2.7, 3.5 and 5.8 ms for H100 8B at batches 1, 16 and 64.

### Q2. How much of the TP overhead collectives account for

- **Traces.** Over the 46 points (device, model, batch and degree) where the traces
  give a share, collectives account for a median 25% of the TP overhead X(k), with a range
  of -15% to 40%. The medians are 24% on H100, 24% on H200 and 26% on A100. Traces
  exist only at batches 1 and 64, the profiled batches. In 11 of the 46 points the
  shares of the single runs differ by more than 20 points or change sign. A collective
  kernel's time includes its wait for the other ranks, and a share is a difference of
  two traces, so a few shares are negative.
- **Benchmark.** Over 70 points, the median share is 18% (14% to 41%).
- **Primary cell.** X(8) is 4.13 ms. Collectives account for 0.66 ms of it in the
  traces and in the benchmark, which is 16%. The trace value is a mean over the four
  runs. Per run it is -1.74 to 1.93 ms, so the two estimates agree here partly by
  chance.
- **Primary cell by category.** After seeing the data I split X(8) by kernel category
  with the graph parse, as the TP = 8 time minus a quarter of the TP = 2 time. GEMM
  is 1.09 ms, attention 0.65 ms, other kernels 0.61 ms, collectives 0.94 ms and time
  outside kernels 0.84 ms. Time outside kernels is about 1.1 ms at both degrees. So
  most of X(8) is GPU kernel time that does not shrink as TP grows.
- **Fidelity.** No profile met the 10% fidelity rule, so X'(k) and the profiles'
  host-time shares are not reported, as declared. The rule compares a profile's
  per-step wall time with the timed step. The runner times a profiled generation from
  starting the profiler until its trace files are written and summarized, and it
  checks for those files once a second. So the per-step wall time (the 33-token time
  minus the 1-token time, over 32 steps) includes the trace export. It came to 4 to 334
  times the timed step, and the rule as built could not pass. After seeing this I
  looked at the GPU side. In the 138 profiles with CUDA graphs, the parsed steps and
  the gaps between them come to 0.95 to 1.66 times the timed step (median 1.25), and
  26 are within 10%.

### Q3. Model error

Measured step over each prediction, default arm, median over configurations with the
range in parentheses:

| TP | P0 | P0 adjusted | P1 | P2 |
| --- | --- | --- | --- | --- |
| 1 | 1.80 (1.47 to 3.18) | 1.68 (1.48 to 2.36) | 1.62 (1.46 to 2.23) | 1.62 (1.46 to 2.23) |
| 2 | 2.39 (1.40 to 4.52) | 2.02 (1.42 to 3.98) | 2.00 (1.40 to 3.77) | 1.95 (1.39 to 3.52) |
| 4 | 3.31 (1.64 to 8.25) | 2.89 (1.66 to 7.27) | 2.87 (1.64 to 6.87) | 2.56 (1.58 to 5.27) |
| 8 | 5.69 (1.99 to 15.93) | 4.83 (2.02 to 14.03) | 4.67 (1.99 to 13.26) | 3.25 (1.76 to 6.16) |

The median error grows with TP for every prediction. In the primary cell the measured
step is 11.50 ms. P0 and P1 are 5.27 ms and P2 is 6.40 ms, so the step is 1.80 times
P2. In eager mode the step is 25.58 ms against an eager P2 of 7.60 ms, 3.36 times.

P2's collective term is a ring AllReduce. In the benchmark, vLLM's graph-captured
AllReduce took a median 2.03 times the ring time (0.68 to 5.33 over 79 device, model,
degree and batch points). With the custom AllReduce off it took 9.10 times (3.94 to
39.75). In the primary cell the custom AllReduce took 4.92 µs against 7.06 µs for the
ring.

### Q4. Energy per token

- **Least energy.** The meter, TDP x k x P2 and the proportional rule pick the same
  degree in all 27 cells. It is TP = 1 for 8B and 13B. For 70B it is the smallest
  degree measured: TP = 2, or TP = 4 at batch 64 on 80 GB boards.
- **8B and 13B.** At TP = 8 the meter gives 1.71 to 2.65 times the TP = 1 energy per
  token. TDP x k x P2 gives 1.31 to 2.15 times and the proportional rule 1.20 to 2.06
  times. The meter is above TDP x k x P2 in all 18 of these cells.
- **70B.** At TP = 8 against the smallest degree, the meter gives 1.14 to 1.37 times,
  TDP x k x P2 1.13 to 1.41 times and the proportional rule 1.08 to 1.29 times.
- **Primary cell.** Energy per token is 32.2 J at TP = 2 and 39.1 J at TP = 8. That is
  1.21 times, and both rules give 1.20 times.

### Q5. Book scenario

H100, Llama-3.1-70B, TP = 8, batch 1, next to `Llama3_70B_ReplicaDecodeBudget`. The
measured kernel times come from the CUDA-graph parse on the driver rank, and each range
is over the four runs. GEMM, collective and other times include the few kernels that
run between graphs. I chose the graph parse for this table after seeing that the
two-trace collective time varies between runs.

| Interval | Scenario | Measured (CUDA graphs) |
| --- | --- | --- |
| Step | 85 ms | 11.50 ms (11.49 to 11.51) |
| GEMM | 34.0 ms (40%) | 7.33 ms (64%) |
| Attention | 20.4 ms (24%) | 0.89 ms (8%) |
| Element-wise and other | 10.2 ms (12%) | 0.97 to 0.98 ms (8%) |
| AllReduce and collectives | 10.2 ms (12%) | 1.16 to 1.23 ms (10 to 11%) |
| Launch and time outside kernels | 10.2 ms (12%) | 1.07 to 1.16 ms, no share |

- Time outside kernels is the timed step minus the profiled kernel times. The
  declared rule uses host time from a profile only when the profile meets the
  fidelity rule, and none did (Q2). So this row is a reading made after the data, and
  it has no share. It includes 0.47 ms of GPU idle time inside each graph.
- The two-trace difference gives the same GEMM, attention and other times within
  0.01 ms. Its collective time on the driver rank varies from -1.47 to 2.16 ms between
  runs. A negative value is possible because it is a difference of two traces, and a
  collective kernel also counts the time it waits for the other ranks.
- In eager mode the step is 25.58 ms (25.23 to 25.82). The two-trace difference gives
  GEMM 7.38 ms (29%), attention 0.85 ms (3%) and other 1.01 ms (4%). Its collective time
  on the driver rank is 6.7 to 32.2 ms, more than the whole timed step in two of the
  four runs, so it is not given as a share.
- With the custom AllReduce off the step is 18.11 ms.
- Llama-3.1-70B has 128,256 tokens against the scenario's 32,000, so its logits GEMM
  is about four times larger.
- GEMM inside the graph reads the layer weights at about 2,370 GB/s. The read check on
  the same boards gave 2,852 to 2,860 GB/s.

### Q6. Collective implementation

- Turning the custom AllReduce off adds 0.91 to 8.13 ms per step.
- Against (2L + 1) x (t_nccl - t_custom) from the benchmark, the measured change is a
  median 0.79 times the prediction over all 34 nccl configurations, with a range of
  0.54 to 1.40.
- For 8B and 13B the measured change is 0.54 to 0.89 times the prediction. For 70B it
  is 0.94 to 1.03 times on A100, 1.29 to 1.32 times on H100 and 1.30 to 1.40 times on
  H200.
- In the primary cell the step grows by 6.61 ms, against 5.13 ms predicted.

### GEMM bandwidth

Layer weights per GPU over GEMM time inside the graph, in GB/s, at batch 1, mean over
the runs:

| Device | Model | TP 1 | TP 2 | TP 4 | TP 8 |
| --- | --- | --- | --- | --- | --- |
| H100 | 8B | 2,611 | 2,337 | 2,097 | 1,602 |
| H100 | 13B | 2,691 | 2,529 | 2,189 | 1,712 |
| H100 | 70B | | 2,783 | 2,618 | 2,369 |
| H200 | 8B | 3,412 | 2,883 | 2,472 | 1,744 |
| H200 | 13B | 3,621 | 3,275 | 2,570 | 1,862 |
| H200 | 70B | | 3,867 | 3,457 | 3,026 |
| A100 | 8B | 1,572 | 1,387 | 1,247 | 993 |
| A100 | 13B | 1,621 | 1,555 | 1,392 | 993 |
| A100 | 70B | | 1,633 | 1,538 | 1,433 |

- The bandwidth falls as TP grows in every row, and at batch 64 too. There it goes
  from 1,385 to 3,734 GB/s at the smallest degree to 932 to 2,869 GB/s at TP = 8.
- In the primary cell, GEMM takes 7.33 ms per step at TP = 8 and 24.98 ms at TP = 2,
  inside and between graphs. A quarter of the TP = 2 time is 6.24 ms, so slower GEMMs
  add 1.09 ms of the 4.13 ms X(8). In Q1 this time looks like part of the fixed cost,
  and it is neither collectives nor host time.
- H200 70B at TP = 2 reads at 3,867 GB/s at batch 1 and 3,734 GB/s at batch 64. The
  board read check, one `sum()` over a 4 GiB tensor, gave 3,721 to 3,727 GB/s. So the
  Q1 floor scaled to that check is not a lower bound there, and this bears on its
  "neither" verdicts for H200 70B.

### Checks

- **Earlier test.** 8B at TP = 1 and batches 1 and 16 is 0.7% to 2.2% faster here than
  in `../gpu-energy-workloads/`, on all three devices.
- **Request timestamps.** The difference method is within -1.6% to +2.2% of vLLM's
  request ITL in all 134 configurations, with a median of +0.3%.
- **Slowdown reasons.** 824 of the 1,460 measured trials (56%) show a slowdown reason
  at a phase boundary. All 824 show SW power cap, and 9 H200 trials also show SW
  thermal. No trial shows HW slowdown, HW thermal or power brake. The analysis
  keeps these trials, as declared.
- **Boards.**

  | Device | Read bandwidth (GB/s) | Idle power (W) | Power limit (W) |
  | --- | --- | --- | --- |
  | H100 | 2,852 to 2,862 | 69 to 83 | 700 |
  | H200 | 3,721 to 3,727 | 76 to 88 | 700 |
  | A100 | 1,632 to 1,651 | 60 to 81 | 400 |

- **Power samples.** Each trial records board power every 0.1 s, as Design says. The
  declared analysis uses no check on these samples, and I did not analyze them.
- **Host CPU loop.** 0.51 to 0.52 s on H100 (Xeon Platinum 8462Y+, both machines),
  0.66 to 0.68 s on H200 (Xeon Platinum 8568Y+) and 1.18 to 1.20 s on A100 (EPYC 7742).
- **Run spread.** No configuration's runs differ by more than 5%. The largest spread is
  4.2%, for H100 70B at TP = 8 with the custom AllReduce off, batch 1.

### The two Modal runs

The Modal run started all 20 containers on 2026-11-22. When the workspace ran out of
funds on 2026-11-23, the two H200 Llama-3.1-8B containers had finished. The H100 8B
repeat 1 container had finished TP = 1 and 2 and 16 of the 18 TP = 4 trials. It left
profiler traces and no trials file. The log shows no trial from the other 17. These
files are kept with the raw data, outside `runs/`, and no verdict uses them. I
analyzed the two finished runs on their own with the same script.

| Configuration | Modal (ms) | RunPod (ms) | Modal over RunPod |
| --- | --- | --- | --- |
| TP 1, default, batch 1 | 5.86 | 6.03 | -2.8% |
| TP 1, default, batch 16 | 6.80 | 6.77 | +0.3% |
| TP 1, default, batch 64 | 9.03 | 8.97 | +0.7% |
| TP 2, default, batch 1 | 5.13 | 4.85 | +5.8% |
| TP 2, default, batch 16 | 5.84 | 5.62 | +3.9% |
| TP 2, default, batch 64 | 7.86 | 7.57 | +3.8% |
| TP 2, nccl, batch 1 | 6.20 | 5.76 | +7.7% |
| TP 2, nccl, batch 64 | 8.96 | 8.60 | +4.1% |
| TP 4, default, batch 1 | 4.05 | 3.84 | +5.5% |
| TP 4, default, batch 16 | 4.90 | 4.64 | +5.6% |
| TP 4, default, batch 64 | 7.15 | 6.90 | +3.6% |
| TP 8, default, batch 1 | 3.68 | 3.47 | +6.0% |
| TP 8, default, batch 16 | 4.60 | 4.30 | +6.8% |
| TP 8, default, batch 64 | 6.89 | 6.66 | +3.5% |
| TP 8, nccl, batch 1 | 5.34 | 5.05 | +5.6% |
| TP 8, nccl, batch 64 | 8.27 | 7.69 | +7.5% |

On Modal the Q1 rule gives fixed per-step cost at all three batches, as on RunPod. These
verdicts are not part of the cell verdicts above. The fitted a is 3.12 to 3.18 ms at
batch 1, 4.11 to 4.16 ms at batch 16 and 6.30 to 6.37 ms at batch 64. On RunPod the same
cells give 2.93 to 3.02, 3.80 to 3.85 and 6.01 to 6.15 ms. The Modal CPU loop took
0.54 s, against 0.66 to 0.68 s on the RunPod H200 pods.
