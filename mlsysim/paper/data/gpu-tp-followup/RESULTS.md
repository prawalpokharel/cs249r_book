# Results of the tensor-parallel decode follow-up

Times are in ms. Names such as T, G, H, W and P0 are defined in `RULES.md`, "Terms". A value pair
is run 1 and run 2. "After the results" marks an analysis that I chose after reading the data.

## Runs

Ten runs finished. The A100, H200 and H100-A runs passed every check. H100-B failed the check
with known delays four times, at TP 8:

| H100-B run | CPU delay, driver (0.90 to 1.10) | CPU delay, worker (0.90 to 1.10) | GPU delay's effect on H (0.10 ms at most) | Used |
| --- | --- | --- | --- | --- |
| 1 | 0.90 | 0.91 | -0.103 ms | no, repeated |
| 1, repeat | 0.99 | 0.895 | -0.019 ms | yes |
| 2 | 0.886 | 0.874 | -0.120 ms | no, repeated |
| 2, repeat | 0.91 | 0.857 | -0.051 ms | yes |

The GPU delay at TP 1 came back at 0.98 and 0.87 in the two runs used. 0.87 passes only because of
change 6, which allows for the GPU's own change of speed.

The rules allow one repeat, which replaces the first run whatever it shows. H100-B was planned as
a descriptive comparison, so its failed check changes no answer.

`pods.csv` lists every pod and its cost, $713 in all.

### What the rule changes did

I changed three checks after the rehearsals and pilots and before these runs. `HISTORY.md` has the
reasons. Without the changes, no run would have counted for question 1:

| Run | Change 5: T within 1% of the timed step, at TP 2, 4 and 8 | Changes 6 and 7: the delay check |
| --- | --- | --- |
| A100 1 | 1.3% at TP 8 | the GPU delay at TP 1 comes back at 1.17 |
| A100 2 | 1.7% at TP 2, 1.8% at TP 8 | the GPU delay at TP 1 comes back at 1.14, and with H from the timed step the worker delay at 0.896 |
| H200 1 | 1.7% at TP 4, 1.4% at TP 8 | with H from the timed step, the GPU delay moves H by 0.13 ms |
| H200 2 | 1.5% at TP 4, 1.3% at TP 8 | the worker delay comes back at 1.12 |
| H100-A 1 | 1.1% at TP 2 and TP 8 | passes |
| H100-A 2 | 1.2% at TP 4 | passes |

- **Change 5** computes H from one set of generations. Before, T and the timed step came from two
  sets, between which the speed of the GPU changes a little.
- **The A100's GPU delay** comes back too long for a known reason. At TP 1 the GPU normally starts
  early in the call that launches the model, and a step with a delay makes it wait for the whole
  call, which takes 0.13 to 0.15 ms there.

## 1. Host share of the fixed cost

Llama-3.1-8B, batch 1, vLLM 0.6.4.post1:

| Machines | Fixed cost a | Host part | GPU part | Host share (range) | Host share with W (range) | Answer |
| --- | --- | --- | --- | --- | --- | --- |
| H100-A | 2.76, 2.77 | 1.03, 1.05 | 1.73, 1.72 | 0.37, 0.38 (0.33 to 0.43) | 0.38, 0.39 (0.34 to 0.43) | mostly GPU |
| H200 | 2.90, 2.95 | 1.07, 1.11 | 1.83, 1.84 | 0.37, 0.38 (0.32 to 0.42) | 0.38, 0.39 (0.33 to 0.43) | mostly GPU |
| A100 | 3.48, 3.45 | 1.52, 1.49 | 1.96, 1.97 | 0.44, 0.43 (0.39 to 0.47) | 0.44, 0.44 (0.40 to 0.48) | mostly GPU |
| H100-B | 3.06, 3.18 | 1.33, 1.45 | 1.73, 1.73 | 0.43, 0.46 (0.39 to 0.50) | 0.44, 0.46 (0.40 to 0.51) | none, descriptive |

W is the part of the wait that happens inside the call that launches the model, 0.02 to 0.03 ms.
The events count it as GPU time, so I give the share without and with it. "Mostly GPU" needs both
ranges below 0.5 in both runs.

- **The range** goes from the lower of the two runs' lower bounds to the higher of the upper
  bounds. Over three quarters of its width is the error that I set in advance, 0.05 ms in H and 1%
  of G. The measurements alone give a width of 0.003 to 0.017. The range describes the machine I
  measured. It does not cover other machines of the type.
- **A100 is the closest to one half.** Its answer would be "undetermined" if the error in H were
  0.075 ms in place of 0.05 ms. With the timed step in place of T, run 2 has a share with W of 0.46
  and a range that reaches 0.51.
- **H at each degree.** At TP 2, 4 and 8 the mean of the two runs is 0.97 to 1.03 ms on H100-A,
  0.99 to 1.06 ms on H200 and 1.29 to 1.47 ms on A100. At TP 1 it is 0.56, 0.57 and 0.69 ms.
- **The first test's data** had suggested 0.34 on H100, 0.37 to 0.39 on H200 and 0.21 to 0.24 on
  A100. On A100 its GPU time came from a profile in which the model ran for 3.32 to 3.33 ms at TP
  8, against 2.89 ms here, so its host share was too low.

### Other models and batch sizes

These were planned as descriptive. All are on vLLM 0.6.4.post1.

| Model | Batch | H100-A | H100-B |
| --- | --- | --- | --- |
| 8B | 1 | 0.37, 0.38 | 0.43, 0.46 |
| 8B | 64 | 0.47, 0.48 | no value, 0.54 |
| 70B | 1 | 0.20, 0.20 | 0.21, 0.22 |

The host part is about the same for 8B and 70B at batch 1, and the GPU part grows with the model.
At batch 64 the host part is 2.9 ms on H100-A and 3.6 ms on H100-B. H100-B run 1 has no value,
because T was 1.3% over the client's step time there and the limit is 1%.

### The GPU part by kind of work (after the results)

Fixed cost of each kind of GPU work on H100-A with vLLM 0.35.0, batch 1, from the same fit on the
kernel times of the profiles. I use 0.35.0 because the profiled step is within 10% of the timed
one there. On 0.6.4.post1 that rule fails in 45 of 80 profiles.

| Model | Matrix multiplies | Attention | Other kernels | AllReduce | Idle inside the model run | Outside the model run | Sum | G's fixed cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8B | 0.37, 0.36 | 0.46, 0.45 | 0.20, 0.21 | 0.38, 0.37 | 0.20, 0.21 | 0.09, 0.08 | 1.70, 1.69 | 1.61, 1.62 |
| 70B | 1.13, 1.07 | 1.09, 1.08 | 0.59, 0.62 | 0.99, 0.89 | 0.63, 0.63 | 0.09, 0.08 | 4.53, 4.37 | 4.31, 4.17 |

No kind of work dominates. AllReduce is 20 to 22% of the sum. The sum is a little over G's fixed
cost, because the model run is up to 4% longer with the profiler on.

### Does host time explain why GPU types differ?

Undetermined. The A100 runs have a fixed cost about 0.7 ms higher than H100-A, of which the host
is 64 to 68%. Against H100-B, the difference is 0.43 and 0.28 ms and the host is 45 and 14% of
it. The ranges include one half because of the error that I set in advance, so more runs of this
kind would not settle it.

| Machines | Against | Run | Difference in a | Of it, host | Host over total (range) | Answer |
| --- | --- | --- | --- | --- | --- | --- |
| A100 | H100-A | 1 | 0.72 | 0.49 | 0.68 (0.43 to 0.96) | undetermined |
| A100 | H100-A | 2 | 0.69 | 0.44 | 0.64 (0.38 to 0.93) | undetermined |
| H200 | H100-A | 1 | 0.14 | 0.04 | 0.29 (-1.17 to 2.25) | undetermined |
| H200 | H100-A | 2 | 0.18 | 0.06 | 0.35 (-0.68 to 1.60) | undetermined |
| A100 | H100-B | 1 | 0.43 | 0.19 | 0.45 (0.04 to 0.92) | none, descriptive |
| A100 | H100-B | 2 | 0.28 | 0.04 | 0.14 (-0.68 to 0.87) | none, descriptive |
| H200 | H100-B | 1 | -0.16 | -0.26 | 1.65 (0.54 to 4.50) | none, descriptive |
| H200 | H100-B | 2 | -0.23 | -0.34 | 1.47 (0.65 to 2.97) | none, descriptive |

The host part follows the speed of the CPU, as a fixed Python loop measures it, from the fastest
machines to the slowest:

| Machines | CPU | Loop (s) | H at TP 8, 8B, batch 1 |
| --- | --- | --- | --- |
| H100-A | Xeon 8462Y+ | 0.51 | 1.02, 1.04 |
| H200 | Xeon 8568Y+ | 0.64 | 1.04, 1.08 |
| H100-B | Xeon 8480+ | 0.68 | 1.30, 1.38 |
| A100 | EPYC 7742 | 1.17 | 1.47, 1.47 |

It does not follow the loop in proportion. H200's loop takes 1.26 times as long as H100-A's, and
its H is 1.03 times as long.

## 2. Replication

Llama-3.1-70B, TP 8, batch 1 on H100-A took 11.53 and 11.55 ms. The first test's mean on that
machine was 11.50 ms. The mean is 0.4% higher, and the limit was 3%.

Every other configuration that this test shares with the first test, as a ratio of the step times:

| Machines | Configurations | Lowest | Highest | Note |
| --- | --- | --- | --- | --- |
| H100-A | 10 | 0.998 | 1.015 | the same machine type and CPU, partly the same machine |
| A100 | 8 | 0.992 | 1.013 | other machines, the same CPU model |
| H200 | 8 | 0.983 | 1.022 | other machines, the same CPU model |
| H100-B | 11 | 0.986 | 1.132 | other machines, another CPU model |

H100-B is up to 13% slower, for 8B at batch 64 and TP 8, where its longer host time counts most. Its 70B
steps at TP 8 are 1.0 and 2.0% above the first test's. The first test could not measure H, so this
compares whole steps only.

## 3. vLLM 0.6.4.post1 against 0.35.0

On H100-A, means of two runs, 128 prompt and 512 output tokens. The last two columns divide the
measured step by P2, MLSys·im's fullest prediction. `versions.csv` has the ranges of the ratios.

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

| Model | vLLM | Fixed cost a | Host part | GPU part | Shape of the timed steps |
| --- | --- | --- | --- | --- | --- |
| 8B, batch 1 | 0.6.4.post1 | 2.76, 2.77 | 1.03, 1.05 | 1.73, 1.72 | fixed per-step cost |
| 8B, batch 1 | 0.35.0 | 1.65, 1.66 | 0.04, 0.04 | 1.61, 1.62 | fixed per-step cost |
| 8B, batch 64 | 0.6.4.post1 | 6.02, 6.02 | 2.85, 2.89 | 3.16, 3.13 | fixed per-step cost |
| 8B, batch 64 | 0.35.0 | 3.07, 3.08 | 0.06, 0.04 | 3.01, 3.05 | neither |
| 70B, batch 1 | 0.6.4.post1 | 5.58, 5.54 | 1.09, 1.10 | 4.49, 4.44 | fixed per-step cost |
| 70B, batch 1 | 0.35.0 | 4.35, 4.21 | 0.03, 0.04 | 4.31, 4.17 | fixed per-step cost |

- **The host wait almost disappears.** Version 0.35.0 schedules the next step while the GPU works.
  1.0 ms more work in the scheduler changes its step by less than 0.01 ms, and the old version's by
  1.0 to 1.1 ms. The host still does its work, and the GPU no longer waits for it.
- **This also checks the host part.** On 8B at batch 1 the fixed cost falls by 1.11 ms in both runs.
  The host part measured on the old version is 1.03 and 1.05 ms.
- **The GPU part changes little.** It is 3 to 7% lower, which is within the measurement error in
  all six comparisons.
- **"Neither"** means that no fit passed the first test's rule. On 0.35.0 at batch 64, vLLM uses
  NCCL's ring AllReduce at TP 8 and its own at TP 2 and 4. The step barely changes from TP 4 to
  TP 8 there, and this may be a reason. I have not tested it.
- **What else differs.** PyTorch 2.5.1 with CUDA 12.4 against 2.14.0 with CUDA 13.0, NCCL 2.21.5
  against 2.30.7, and newer attention kernels. At batch 1 both versions use the same AllReduce
  kernel. Models, prompts, sampling, batch limits and precision are the same.

## 4. Next to the paper's NIM points

Llama-3.1-70B with one request on H100-A. NIM ran Llama-3.3-70B, which has the same architecture.
The brackets divide each step by the NIM value. NIM's engine, release and token counts differ, so
this is a comparison with no pass or fail.

| NIM point | Prompt/output tokens | NIM | vLLM 0.6.4.post1 | vLLM 0.35.0 |
| --- | --- | --- | --- | --- |
| NIM 1.5.0, fp16 | 200/200 | 19.11 | 17.66 (0.92) | 15.73 (0.82) |
| NIM 1.8.0, bf16 | 1000/1000 | 15.49 | 17.64 (1.14) | 15.77 (1.02) |

Step less the weight-read floor P0, in ms. This is the gap that the paper's Benchmark 2b looks at (after
the results):

| Engine | TP 4 | TP 8 |
| --- | --- | --- |
| NIM 1.8.0, bf16 | 4.95 | 4.98 |
| vLLM 0.35.0 | 5.04, 5.29 | 4.87, 4.91 |
| vLLM 0.6.4.post1 | 6.92, 7.03 | 6.26, 6.28 |

On both engines the gap changes by 11% or less while the floor halves, so both show the pattern in the
paper. The token counts differ: 1000/1000 for NIM and 128/512 here.

## 5. One time per layer (after the results)

The number per layer is the fixed cost of 8B at batch 1 on H100-A over its 32 layers. "With it" adds
the number times the layers to P1, the `ServingModel` step split ideally over the GPUs. 0.6.4.post1 is
compared with the first test's steps, and 0.35.0 with this test's. Errors are against the measured
step, with the median of their sizes and the largest one.

| vLLM | Steps | Count | With it | P2 |
| --- | --- | --- | --- | --- |
| 0.6.4.post1 | 13B and 70B, batch 1, TP 2 to 8 | 18 | 5.6% (16%) | 46.7% (72%) |
| 0.6.4.post1 | 8B on H200 and A100, batch 1, TP 2 to 8 | 6 | 12.3% (19%) | 66.4% (75%) |
| 0.6.4.post1 | 13B and 70B, batch 16, TP 2 to 8 | 18 | 16.8% (36%) | 53.7% (75%) |
| 0.6.4.post1 | 13B and 70B, batch 64, TP 2 to 8 | 16 | 31.2% (50%) | 57.6% (76%) |
| 0.6.4.post1 | 8B, batch 64, TP 2 to 8 | 9 | 45.4% (58%) | 75.3% (84%) |
| 0.6.4.post1 | 13B and 70B, batch 1, TP 1 | 3 | 2.3% (13%) | 32.2% (40%) |
| 0.35.0 | 70B, batch 1, TP 2 to 8 | 10 | 7.3% (9%) | 29.8% (37%) |
| 0.35.0 | 8B, batch 64, TP 2 to 8 | 6 | 21.5% (37%) | 55.8% (65%) |

- The steps are too long to be explained by one number at larger batches, where both the host part
  and the GPU part grow.
- 8B on H200 and A100 needs more than H100-A's number, 91 and 108 µs per layer against 86.
- The number has the AllReduces in it. A model that adds an AllReduce term needs a smaller one.
- I first tried a formula with three numbers for each GPU type, for the slope, the GPU time per layer
  and the host time. It fits better. I prefer one number, because the host part changes with the CPU
  and the slope is not the bandwidth that the GPUs reach in a read test.

## Checks on the measurement

- **Two ways to time a step.** T comes from generations after the timed trials. Over the 196
  configurations and runs, T differs from the timed step by 0.5% in the median, by more than 1% in
  37 and by at most 3.6%. In the 24 values behind the table of section 1, 13 differ by more than
  1%.
- **GPU time against the profiler.** They agree within 4% in every configuration (limit 5%).
- **Profiles.** The profiler makes the step longer on 0.6.4.post1. In the 24 profiles behind the
  table of section 1 the step is 12 to 47% longer, so I use only the GPU's busy times from them,
  and the idle share of the launch call for W.
- **The start of the model run.** With the profiler on, the GPU waits 0.24 to 0.71 ms inside the
  launch call at TP 8, against 0.02 to 0.03 ms without it. If that longer wait were real, most of
  the fixed cost on A100 and H200 would be host time. The GPU delay shows that it is an effect of
  the profiler. A hidden wait at the start of the model run would make the delay come back short at
  TP 8, and in five of the six runs of section 1 it comes back at 1.01 to 1.04 ms for a delay of 0.99 to
  1.00 ms. In A100 run 1 the delay itself was measured as 1.11 ms and came back at 1.04 ms. I do not
  know why that delay was longer. (after the results)
- **Slow generations.** On 0.6.4.post1, 80 of 1,520 generations had 0.1 s or more of extra host
  time, 68 of them at batch 64. On 0.35.0 none of 440 did. They are in the means.
- **Gaps inside the model run.** G includes short gaps between kernels, about 0.20 ms of the 1.7 to
  1.8 ms GPU part on H100-A and H200 and 0.03 ms on A100.
- **The probe's own cost** is about 0.2% of a step in the rehearsals ("Rehearsals and pilots" in
  `HISTORY.md`).
- **Delays on 0.35.0 and at batch 64.** The delay check was on 0.6.4.post1 at batch 1, TP 1 and 8.
  The other cases have weaker checks or none.
- **Measured and not analysed.** Each run also has the GPUs' memory bandwidth, an AllReduce
  benchmark, idle power and clock readings.

## Why H100-B failed its check (after the results)

The check uses the mean step. In 15 to 17% of H100-B's steps at TP 8 the step is more than 0.4 ms
over the median, and these long steps add 0.20 to 0.22 ms to the mean. A longer step has fewer of
them. With the worker delay they add 0.13 ms, so a part of the delay seems to be missing.

In a typical step nothing is missing. With the median over single steps, every 1.0 ms CPU delay
comes back at 0.98 to 1.04 ms in all eight runs that the analysis uses, H100-B included, and the GPU
delay moves H by at most 0.03 ms. `typical_steps.csv` has these values.

A100 has as many long steps as H100-B, and H200 and H100-A have fewer. The host share from typical
steps is lower everywhere, so the long steps do not change the answer to question 1:

| Machines | Long steps at TP 8 | Host share, mean step | Host share, typical step |
| --- | --- | --- | --- |
| H100-A | 11%, 11% | 0.37, 0.38 | 0.35, 0.35 |
| H200 | 4%, 7% | 0.37, 0.38 | 0.36, 0.36 |
| A100 | 17%, 17% | 0.44, 0.43 | 0.39, 0.39 |
| H100-B | 15%, 17% | 0.43, 0.46 | 0.39, 0.41 |

## Extra runs on other machines

Change 18 planned one more A100 run and one more H200 run on other machines. I made neither. The
credit did not cover the H200 run, and no A100 machine that passes the checks was free (changes 22
and 24 in `HISTORY.md`). So this test does not show how much the A100 and H200 results differ
between machines.
