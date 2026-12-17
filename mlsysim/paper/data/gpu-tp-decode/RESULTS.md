# Results of the tensor-parallel decode test

Written 2026-12-10, after the last declared run. All 20 declared runs finished, and
all 134 configurations were measured. The analysis excluded no run, trial or
configuration in `runs/`.
The numbers come from `analyze_tp_decode.py` on `runs/`, and its summaries are in this
folder.

In more detail than in `README.md`:

- Over the TP degrees above 1, 24 of the 27 cells get the verdict fixed per-step cost
  on P0, two more get closer to fixed, and one gets neither. In the primary cell the
  fixed cost is 5.5 ms of an 11.5 ms step.
- Collectives account for a median 25% of the TP overhead in the traces and 18% in
  the benchmark. The trace shares vary widely between runs.
- P2 underestimates the step by a median factor of 1.62 at TP 1 and 3.25 at TP 8. In
  the primary cell it predicts 6.40 ms against a measured 11.50 ms.

## Q1. Fixed cost or constant fraction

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
  bandwidth on smaller shards ("GEMM bandwidth" in `HISTORY.md`). a also grows with batch, for
  example about 2.7, 3.5 and 5.8 ms for H100 8B at batches 1, 16 and 64.

## Q2. How much of the TP overhead collectives account for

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

## Q3. Model error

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

## Q4. Energy per token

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

## Q5. Book scenario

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

## Q6. Collective implementation

- Turning the custom AllReduce off adds 0.91 to 8.13 ms per step.
- Against (2L + 1) x (t_nccl - t_custom) from the benchmark, the measured change is a
  median 0.79 times the prediction over all 34 nccl configurations, with a range of
  0.54 to 1.40.
- For 8B and 13B the measured change is 0.54 to 0.89 times the prediction. For 70B it
  is 0.94 to 1.03 times on A100, 1.29 to 1.32 times on H100 and 1.30 to 1.40 times on
  H200.
- In the primary cell the step grows by 6.61 ms, against 5.13 ms predicted.
