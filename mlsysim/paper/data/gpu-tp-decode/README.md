# Tensor-parallel decode: measured latency, collectives, and board energy

This test measures decode inter-token latency (ITL) and GPU-board energy of
single-node tensor-parallel (TP) serving at several TP degrees. It also measures
the AllReduce on its own, and compares both with MLSys·im predictions written
before any run.

It tests the account in the paper's Benchmark 2b that "a fixed per-step cost, such
as tensor-parallel collectives and runtime overhead, fits this pattern better than
a constant fraction of peak bandwidth." That account rests on published NIM
measurements from different releases and precisions, which cannot separate the two.

Everything above "Results" was written before any run, including the pilot.
`plan.json`, `predictions.csv`, and `../../scripts/analyze_tp_decode.py` were
committed first. Every run manifest records the plan's SHA-256, and the analysis
refuses runs measured under another plan.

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
  report the plan's name, and records `nvidia-smi topo -m`.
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
cell is left out), and H200 and A100 with 8B at TP 2, 4 and 8. `pilot_gates` in that file lists
what it must show before the declared runs start. Its numbers are not used. Any
change made after it is listed below.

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

  The trials files and raw profiler traces are in the raw-data repository.
- Summaries from `../../scripts/analyze_tp_decode.py`: `summary.csv`,
  `tp_scaling.csv`, `overhead.csv`, `collectives.csv`, `energy_choice.csv`,
  `profile.csv` and `consistency.csv`.

Scripts:
- `measure_tp_decode.py` (runner);
- `tp_collectives.py` and `tp_profile.py`;
- `modal_tp_decode.py` (launcher);
- `predict_tp_decode.py` and `analyze_tp_decode.py`.

`measure_gpu_energy.py` and `gpu_energy_protocol.py` are imported and left unchanged.

## Limits

- One engine, vLLM 0.6.4.post1. Other runtimes may have smaller per-step costs.
- One node with NVLink and NVSwitch. No multi-node TP.
- fp16, 128-token prompts, 512 output tokens.
- GPU boards only.
- Modal runs containers in gVisor, which adds cost to system calls. vLLM's TP
  workers synchronize through shared memory and the host. The CPU check shows how
  hosts differ, but this test cannot remove the sandbox's share of host time.
- Modal does not expose the host machine. The runs of a configuration are known to be
  different containers, and nothing more is known about their machines.

## Results

Not run yet.
