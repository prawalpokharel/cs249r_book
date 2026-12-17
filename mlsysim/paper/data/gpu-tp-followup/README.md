# Tensor-parallel decode follow-up: host time, replication and engine version

This test follows the tensor-parallel (TP) decode test in `../gpu-tp-decode/`. That
test found a fixed per-step cost in 24 of 27 cells, well above MLSys·im's predictions,
and could not say what the cost is made of. Its host-time measurement failed, because
the profiled steps included the trace export.

This test asks three things:

1. How much of the fixed cost is time the GPU waits for the host (the CPU and the
   serving software)?
2. Does the first test's main result, 11.50 ms per step, come out again?
3. How does the step change from vLLM 0.6.4.post1 to vLLM 0.35.0 on one machine?

**Status.** The rehearsals and the four pilots are done. Their measurements are not results.
The declared runs finished on 2026-12-17 at 01:40 UTC. All A100, H200 and H100-A runs passed their
checks. Both H100-B runs and both of their repeats failed the recovery rule ("Stages", step 6).
The results are not written yet.

The rules below were written before any declared run. The first version, commit
`8674489dd5` (2026-12-11), has the plans, the predictions and the analysis with its
tests. Commit `d87415d67a`, an hour later and before any run, moved every pod type to
RunPod, changed both plans and raised the estimate and the stop. The rehearsals then led
to the changes in "Changes after stage 1", and the sections below give the rules as they
are now. Every run's manifest records the SHA-256 of `plan.json`, and the analysis
refuses a run measured under another plan.

## Terms

| Term | Meaning |
| --- | --- |
| TP k | One model split over k GPUs of one machine |
| Step | One decode step, which gives each request in the batch one token |
| ITL | Inter-token latency, the time of one step, from the timed trials |
| P0 | MLSys·im's floor for a step: weights over k times the memory bandwidth |
| P2 | MLSys·im's fullest prediction: its serving model's step divided over k GPUs, plus AllReduces |
| a | The fixed cost: the part of the step that does not shrink as k grows, from a fit |
| T | The time of one step, from GPU events in separate "span" generations |
| G | The GPU's working time in a step |
| H | T - G, the host time on the critical path |
| W | The time the GPU waits for the host's graph launch call, which G includes |
| Cell | One pod type, model and batch, over TP 2, 4 and 8 |
| L1 | The rehearsal on a pod with 2 GPUs, before the pilots |

## How to check this folder

From `mlsysim/`, with the repository's Python environment:

```bash
python paper/scripts/tp_followup/build_plan.py --check
python paper/scripts/predict_tp_decode.py --data paper/data/gpu-tp-followup --check
python paper/scripts/tp_followup/analyze.py --check
python paper/scripts/tp_followup/other_machines.py --check
python -m pytest tests/test_tp_followup_*.py
```

The third and fourth commands need the finished runs, so they report their outputs as stale
until then.

## What the first test left open

- Each GPU type ran on one provider and one CPU model, so host, platform and GPU are
  mixed in every comparison between GPU types.
- Host time on the critical path was not measured.
- The board read check (`sum()` over 4 GiB) reached 78 to 85% of rated bandwidth, and
  the H200 70B GEMMs ran faster than it.
- One engine version (vLLM 0.6.4.post1, from late 2024), one length pair (128 prompt
  and 512 output tokens), and Llama in fp16.
- Two runs per cell, and four for the main configuration.
- Several of its analysis changes were made after its last run. Its README lists them.

## Questions

Each question has a rule written before any run. Everything else is descriptive. The
answers are reported whichever way they go.

- **F1. Host share.** On H100, H200 and A100 with vLLM 0.6.4.post1, how much of the
  fixed cost a is host time on the critical path? Does host time explain why a differs
  between GPU types?
- **F2. Replication.** Does the main configuration (H100, Llama-3.1-70B, TP 8, batch 1,
  vLLM 0.6.4.post1) reproduce the first test's 11.50 ms on the same CPU model? The step
  and the host time on an H100 host with another CPU are descriptive.
- **F3. Engine version.** On one machine, with the same weights, prompts, sampling,
  degrees and engine settings, how do the step, a, the host time and MLSys·im's error
  change from vLLM 0.6.4.post1 to vLLM 0.35.0?
- **F4. Paper anchor.** Llama-3.1-70B at TP 4 and batch 1, at 200/200 and 1000/1000
  prompt and output tokens on both versions, next to the paper's NIM points for
  Llama-3.3-70B-Instruct, which has the same architecture: 19.11 ms (NIM 1.5.0, fp16,
  200/200) and 15.49 ms (NIM 1.8.0, bf16, 1000/1000). This is descriptive, because
  NIM's engine and release differ.

## Predictions

`predictions.csv` gives P0, P0 adjusted, P1 and P2 for every configuration, the anchor
lengths included. `../gpu-tp-decode/README.md` defines them. They were written before
any run by the first test's script, unchanged:

```bash
python paper/scripts/predict_tp_decode.py --data paper/data/gpu-tp-followup
```

Run it with `--check` to compare. Without `--check` it writes both files again, with a new
commit and date in `predictions.provenance.json`.

`predictions.provenance.json` records the SHA-256 of the plan and of the script, the
package version and the commit the package was read from. The energy columns come
with the script, and no question here uses them.

## Machines

Every host must have 8 GPUs and a driver that supports CUDA 13, because vLLM 0.35.0
pins torch 2.14.0 built for CUDA 13. H100-A runs on Vast.ai, on the machine of the first
test's 70B H100 runs (changes 10 and 19). Every other pod is a RunPod Secure Cloud pod. RunPod
does not list a host's CPU before the pod exists, so every pod checks its CPU model, GPUs
and driver before anything is installed. A pod on the wrong host is deleted at once, and
that does not count as an attempt. The job leaves that data center or machine out and
tries or waits for another one. It gives up after 4 pods that are wrong, slow or never
come up.

| Order | Pod type | Where | CPU | vLLM | Runs |
| --- | --- | --- | --- | --- | --- |
| 4 | H100-A | Vast.ai machine 160176 | Xeon Platinum 8462Y+ | 0.6.4.post1 and 0.35.0, two environments in one pod | 2 |
| 1 | A100 | RunPod Secure, the first test's host type | EPYC 7742 | 0.6.4.post1 | 2 |
| 2 | H200 | RunPod Secure, the first test's host type | Xeon Platinum 8568Y+ | 0.6.4.post1 | 2 |
| 3 | H100-B | RunPod Secure, 8x H100 SXM with any other CPU model | another model | 0.6.4.post1 | 2 |

The first test ran its H100 configurations on two Vast.ai machines of one host account:
160176 (all four 70B runs and one 8B run) and 160308 (the other three runs). On 160176,
F2 repeats the first test's main configuration on the same machine, so it shows how well
the result repeats there and says nothing about other machines. Each manifest has the
UUIDs of its GPUs. The report uses them to say whether the two runs of a pod type had the
same machine, and whether the first test ran on it.

The two A100 runs had one machine, and so did the two H200 runs. Change 18 planned one more
run of each type on another machine. They were not run before the results were read, because
the RunPod credit did not cover them (change 21). The A100 one was added afterwards (change
22). The rules for them are:

- The pod goes to a data center that had no declared run of its type, so its GPUs are
  others. The CPU model and the plan are the same.
- The run goes into `other-runs/`. `analyze.py` does not read that folder, so the extra runs
  change no verdict. `other_machines.py` puts each one next to the two declared runs in
  `other_machines.csv`, without a verdict or a bar.
- It gets the same checks as a declared run. There is one attempt and no repeat, and Results
  says which checks it failed, if any. Results reports both runs whatever they show.
- It can run at the same time as an H100-A run, which is on another machine and provider.
- If no such machine is in stock before the last declared run is finished, or the credit
  does not cover the run, it is reported as not run.

A device gap against H100-A compares a RunPod pod with a Vast.ai instance. Both are Docker
containers of the same image with all 8 GPUs of the machine, and they run the same files
with the same packages. The platform could still matter, so `device_gap.csv` also gives
each gap against H100-B, which is on RunPod, without a verdict. H100-B differs from
H100-A in the CPU, the machine, its kernel and the platform, so its results are
descriptive.

## Engines

- Both versions use the same weights and revisions, fp16, greedy sampling, the same
  random prompts (seed 2208), `max_num_seqs` 64, chunked prefill and prefix caching
  off, and custom AllReduce on. F3 therefore compares the two engines under the same
  settings. These are not each version's defaults.
- `max_model_len` is 1024, as in the first test, whose captured block tables depend on
  it. The two anchor configurations run in separate engines at 2048.
- vLLM 0.6.4.post1 sets `VLLM_ATTENTION_BACKEND=FLASH_ATTN`, as the first test did.
  vLLM 0.35.0 uses its default backend. The backend and the AllReduce path are read
  back from every rank and recorded.
- Both environments run Python 3.11.18. `requirements-v064.txt` is the first test's
  lock, copied byte for byte. `requirements-v035.txt` is compiled from
  `requirements-v035.in` with uv 0.13.6. `VLLM_NO_USAGE_STATS=1` is set, and
  `HF_HUB_OFFLINE=1` once every weight shard matches its SHA-256 in `plan.json`.
- Llama-3.1-70B at TP 2 runs at 0.95 GPU memory utilization, as in the first test.
  Every other engine runs at 0.85.
- GPU placement and order follow the first test. Run 1 goes up the TP degrees on
  GPUs 0 to k-1, and run 2 goes down them on GPUs 8-k to 7. On H100-A, run 1 starts
  with 0.6.4.post1 at TP 1 and 4 and with 0.35.0 at TP 2 and 8, and run 2 mirrors it.

## Configurations

| Block | Pod types | Model | TP | Batch | Prompt/output | Knob | Configurations |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Host 8B | all | Llama-3.1-8B | 1, 2, 4, 8 | 1 and 64 | 128/512 | none | 8 |
| Controls 8B | all | Llama-3.1-8B | 1 | 1 | 128/512 | driver delay 0.5 and 1.0 ms, then 0 again, GPU sleep | 4 |
| Controls 8B | all | Llama-3.1-8B | 8 | 1 | 128/512 | driver delay 0.5 and 1.0 ms, then 0 again, worker delay 1.0 ms, GPU sleep | 5 |
| Main 70B | H100-A, H100-B | Llama-3.1-70B | 2, 4, 8 | 1 | 128/512 | none | 3 |
| Anchor 70B | H100-A | Llama-3.1-70B | 4 | 1 | 200/200 and 1000/1000 | none | 2 |

That is 17 configurations per run on A100 and H200, 20 on H100-B, and 22 per version
on H100-A, 98 in all, each measured in both runs. Each control configuration runs in
the engine of its degree, and the two anchor configurations share one engine per
version.

## Measurements

### Timed step

As in the first test, each configuration has one warm-up and five timed trials. A
trial has an idle phase, repeated one-token generations and repeated full generations.
The decode step is the difference between the last two, divided by the output tokens
minus one. Per run, the step is the mean over good trials with a 95% t interval.
Across runs it is the mean of the runs.

- On 0.6.4.post1, vLLM's request timestamps give a second estimate, and the scheduler's
  preemption counter must not move during a trial.
- On 0.35.0, request timestamps need stats logging, which adds engine work. The span
  period T below is the cross-check there. The KV capacity the engine reports must
  cover batch x `max_model_len`, so no preemption is possible. A configuration whose
  cache is smaller fails.

Spans, profiles and the GPU-sleep calibration never run during a timed trial.

### Step spans

A vLLM plugin, `tp_decode_probe`, records CUDA events on each rank's compute stream
during ten span generations per configuration. They run after the timed trials, in the
same engine and at the same lengths. Events go into a preallocated ring that is read
after each generation. Nothing is synchronized and no file is written per step. The
probe only updates its counters in a shared-memory control file.

| Event | vLLM 0.6.4.post1 | vLLM 0.35.0 |
| --- | --- | --- |
| E, entry | start of `ModelRunner.execute_model` | start of `Worker.execute_model` |
| L, launch | just before `self.graph.replay()` | just before the full-graph run |
| X, forward end | after the forward | after the forward |
| Z, step end, driver only | after sampling | after `Worker.sample_tokens` |

Per configuration and run:

- **T**, the span period, is the mean time between successive L events on rank 0.
- **Gm** is the minimum over ranks of X - L per decode step, averaged over steps. The
  last rank to launch waits least inside its collectives, so its forward is the
  closest to pure GPU work.
- **Go = Gt + Gp** is rank 0's GPU busy time between two forward blocks in the profile
  below. Gt is the tail after the forward (logits, sampling, copies), and Gp is the
  work before the launch. They are split at the last device-to-host copy. A collective
  kernel in either part is counted at its minimum duration over ranks. A control
  configuration takes Go from its base configuration, which the knob does not touch.
- **G = Gm + Go** is the GPU time on the critical path.
- **H = T - G** is the host time on the critical path. T and Gm come from the same span
  generations.
- **W** is the time the GPU waits for the graph launch call (change 12). On 0.6.4.post1 the
  GPU has nothing left to do when L is recorded. It starts on the graph only when the
  host's launch call returns, so Gm includes that call. The A100 at TP 1 is the exception:
  its GPU starts 0.02 ms into the call.

  The probe times the call C with the host's clock on every rank in every span step. The
  ranks' calls take different times, so the call's part of Gm is the minimum over ranks of
  X - L less the minimum over ranks of X - L - C. The profile gives the share of the call
  with the GPU idle, and W is the product of the two. In the pilots' traces this is within
  0.015 ms of the wait read from the kernels' own start times, in all 24 base profiles.
  H + W is the host time with that wait counted as host time.

  In the pilots' traces of Llama-3.1-8B at TP 8 and batch 1, with the profiler running, the
  wait is 0.28 ms on H100-A, 0.45 ms on H100-B, 0.63 ms on A100 and 0.79 ms on H200. H
  alone is therefore too low by a different amount on each GPU type.

A span generation counts when rank 0 is present, every rank recorded the same number
of steps, and at least the output tokens minus 2 decode steps follow each other. H
needs all of these:
- at least 4 good timed trials and 8 of the 10 span generations;
- T within 1% of the client's step time for the same span generations (wall time less a
  one-token generation, as in a trial), which shows that the spans cover the whole step;
- a profile summary for Go, the configuration's own or, for a control, its base
  configuration's;
- probe counters that show no knob problem (see "Controls").

Before measuring, each engine runs two check generations of 8 and 16 output tokens.
Every process must report a heartbeat, and each added decode step must replay exactly
one CUDA graph on every rank. An engine that fails either check is not measured. On
0.35.0 the engine core also sends steps with no scheduled tokens near the end of a
generation. They run no forward, and the probe does not count them. The probe counts
its own errors and ring overflows, and a span or profile generation with any is not
used.

### Controls

A control configuration repeats a base configuration with one knob set. Knobs change
through the probe's control file, without an engine restart.

- **Driver delay.** A busy-wait at the start of each engine step in the scheduler's
  process, outside every span. H must rise by the delay.
- **Worker delay.** A busy-wait between E and L in every worker process (ranks 1 to
  k-1, the driver has none), at TP 8. H must rise by the delay.
- **GPU sleep.** About 1 ms of `torch.cuda._sleep`, enqueued just after L on every rank,
  inside the span. G must rise by its measured length, and H must change by less than
  0.1 ms.

The probe's counters during the timed trials must show that each knob acted where it
was set and nowhere else, on every configuration. A configuration where they do not
has no H, and a control with such a problem fails. Each change is measured from the
mean of the base configuration and the repeated zero-delay configuration. Their
difference also shows drift.

**Recovery rule**, per run, on vLLM 0.6.4.post1: the 1.0 ms driver delay at TP 1 and
8, the 1.0 ms worker delay at TP 8, and the GPU sleep at TP 1 and 8 must each come
within 10% of the expected change. The GPU sleep's change in G is allowed another 2% of
the baseline G (change 6). H and G are medians over the span generations in this rule
alone (change 7). The GPU sleep must also leave H within 0.1 ms, so
it needs H as well as G. Every check needs H or G on the control, on its base
configuration and on the repeated zero-delay configuration. The 0.5 ms driver delay is
reported without a bar. On 0.35.0, asynchronous scheduling
hides a delay whenever host time plus the delay is shorter than the GPU step, so the
controls there are descriptive.

**Level check:** Gm must be within 5% of the profile's forward span, the time from the
first to the last kernel of the graph replay, at its minimum over ranks per step as
for Gm. The forward busy time is reported too. It leaves out the idle gaps between
kernels inside the graph, which are part of X - L. This reference was chosen after the
span definitions were applied to the first test's traces (`first-test-spans.csv`, 125
profiles from 18 runs). On their 103 multi-GPU profiles, forward span over forward
busy time was 1.001 to 1.029 on A100, 1.015 to 1.090 on H100 and 1.018 to 1.098 on
H200. A check against busy time
would have failed 27 of the 103 multi-GPU profiles with nothing wrong.

The check does not test G - W, the GPU time that goes with H + W. On 0.6.4.post1 Gm
includes the launch call and the profile's forward span does not, yet the two agree within
3% in the L1 and pilot runs. The profiler seems to lengthen the graph by about as much as
the call adds. `steps.csv` therefore also gives (Gm - W) / forward span
(`level_less_wait`), without a limit. With the pilots' waits, read under the profiler, it
would be 0.62 to 0.86 at TP 8 and batch 1.

### Profiles

Each base configuration gets one profiler window of 64 decode steps, after its span
generations and with every knob off. The window is centred on the mean context:
decode steps 224 to 287 at 128/512, 68 to 131 at 200/200 and 468 to 531 at 1000/1000.
The plugin starts `torch.profiler` on every rank, with CUDA activity only and no
stacks, shapes or memory. Each rank's trace is summarized on the pod, and the
summaries are copied back first. Kernel time per step by category (GEMM, attention,
collective, other, memcpy and memset) uses the first test's name rules, with more
collective names (broadcast, reduce-scatter, multimem, one-shot and two-shot). The
same names decide which kernels in Go are counted at their minimum over ranks. In each
step, categories are read on the rank with the least forward busy time. They are
reported for profiles whose step period is within 10% of the timed step.

### Other checks on every pod

- **Idle power** of every board, before any engine.
- **Bandwidth probe**, before the first engine, on every GPU, in the 0.6.4.post1
  environment and also in the 0.35.0 environment on H100-A. It runs 20 repeats of an
  fp16 GEMM for each layer weight shape of each model at each degree, at M = 1 and 64,
  rotating over enough weight copies to exceed the L2 cache. It also times an 8 GiB
  device-to-device copy and the first test's `sum()` read check.
- **Collectives benchmark**, the first test's `tp_collectives.py`, unchanged, in the
  0.6.4.post1 environment at each degree above 1.
- **Clock sampler**, a separate process that reads every GPU's board power, SM and
  memory clocks and clock event reasons every 0.1 s.
- **CPU loop**, the first test's single-thread Python loop, at pod start and between
  configurations.

## Decision rules

Statistics follow the first test. Means are taken over trials per run, then over runs.
Intervals are 95% bootstrap percentile intervals, from the 2.5th to the 97.5th
percentile of 2,000 resamples. They draw trials within a run for ITL. Span generations
within a run are drawn for T, Gm and the launch call together. Each configuration's draws
use their own generator, seeded from 2208, the pod type, the run and the configuration.
Profile times enter as measured.

Resampling the generations of one engine start shows only how much they differ from each
other. F1 and the device gap therefore also add a declared measurement error to every
draw (change 13): a normal error in H with a standard deviation of 0.05 ms, and one in G
of 1% of G. The error in H moves time between H and G and leaves T unchanged. The sizes
are half the limits the recovery rule allows, 0.1 ms and 2%.

In the L1 and pilot runs before the fourth L1, 10 configurations were measured twice in
one engine on 0.6.4.post1. From those pairs, the standard deviation of one value is
0.035 ms for H and 0.7% for G. At TP 8 alone it is 0.055 ms for H, from four pairs that
differ by 0.03 ms (A100), -0.02 ms (H100-A), 0.09 ms (H100-B) and -0.13 ms (H200, from
slow generations). That is slightly above 0.05 ms, but it includes the spread between
generations, which the resampling adds on top of the declared error. None of this shows
how much two engine starts or two machines differ. Two runs per pod type are the only
check on that, and they must agree.

A verdict is made per run, and a cell's verdict comes from its runs in this order:
1. If any run has no verdict, the cell has none.
2. If only one run exists, for example after a second failed pod, the cell is
   "undetermined".
3. If the runs differ, the cell is "undetermined".
4. Otherwise the cell has the runs' common verdict.

**F1**, per pod type, vLLM 0.6.4.post1, Llama-3.1-8B, batch 1:

- **Fit.** T(k) = a + b x P0(k) over TP 2, 4 and 8, by least squares with weights
  1 / T(k)^2. H(k) and G(k) are fitted with the same design and weights, so
  a = a_H + a_G exactly. The first test's Q1 rule (relative error, f <= 1) is applied
  to ITL(k), as in the first test, and the results say whether its bound on f binds.
- **Host share.** a_H / a with its interval, computed twice: with H, and with H + W. Each
  gives "mostly GPU" if the upper bound is below 0.5, "mostly host" if the lower bound is
  above 0.5, and "undetermined" otherwise. The run's verdict is the answer both give, and
  "undetermined" if they differ. The share from medians, which slow generations do not
  move, is reported next to it without a verdict.
- **Which runs get a verdict.** A run needs H at TP 2, 4 and 8, the level check at
  those degrees, W there, and the recovery rule, which needs H at TP 1 and 8 (see
  "Controls").
- **Expected value.** The first test has a step time without the profiler and GPU times
  from a profile. The same fit on their difference gives a share of 0.34 on H100 (a_H 0.9
  of 2.65 ms), 0.37 to 0.39 on H200 and 0.21 to 0.24 on A100. The profile's GPU time
  leaves the launch wait out, but the profiler also lengthens it, by about as much ("Level
  check"). So these shares are the best guide to the share with H. Adding the wait as it is
  under the profiler gives roughly 0.35 to 0.40 on A100, 0.45 on H100 and 0.6 or more on
  H200. "Mostly GPU" is therefore likely with H, and "undetermined" is a likely verdict on
  H200, where H + W can fall on the other side of 0.5. The size of a_H tells more than the
  verdict. I rewrote this paragraph with change 12, before any declared run.
- **Device gap.** A100 against H100-A, and H200 against H100-A, with runs paired by
  repeat index. A pair needs both runs, and each needs an F1 verdict, else the pair has
  no verdict. In each pair, the difference in a_H over the difference in a, with its
  interval, computed with H and again with H + W as above:
  - "undetermined" if the interval of the difference in a includes 0;
  - else "host explains the gap" if the lower bound is at least 0.5;
  - else "host does not explain it" if the upper bound is below 0.5;
  - else "undetermined".

  The gap's verdict comes from the pairs as above, and only where the answers with H and
  with H + W agree. A missing run on either side leaves one pair, so the gap is
  "undetermined". For H200 the difference in a is only about 0.28 ms, so "undetermined"
  is the likely outcome there.
- **Descriptive.** The same decomposition, without a verdict, for H100-B's 8B batch-1
  cell, for 8B batch 64 and 70B batch 1 on H100-A and H100-B, and for 8B batch 1 on
  0.35.0.

**F2:** the main configuration on H100-A passes if its step, averaged over the two
runs, is within 3% of 11.50 ms, the first test's mean. The first test's four runs on this
machine were within 0.2% of each other, so a pass is likely. With one run it is
"undetermined". If H100-A has to run on a host without the 8462Y+ (see "Failures"),
F2 is descriptive. The CPU is compared by its model number, because hosts with the
same CPU name it differently. A miss is reported with its size, next to the plugin
and sampler checks from L1, and no run is added to chase it. H100-B's main
configuration and 8B cell are compared with H100-A without a bar, with H on both and
the ratio of their CPU loop times. H against the CPU loop time is also reported across
all four host types, without a bar. `steps.csv` gives H and the CPU loop time for
every configuration and run.

**F3**, on H100-A, with no pass bar: per configuration, the 0.35.0 over 0.6.4.post1
step ratio with its interval, the Q1 rule on each version run by run (8B at batch 1
and 64, and 70B at batch 1), H and G on each version (descriptive on 0.35.0), and P2's
error on each.

**F4**, with no pass bar: the measured steps on both versions next to the two NIM
values.

Every Host 8B and Main 70B configuration on 0.6.4.post1 is also compared, without a
bar, with the same configuration in the first test on the same GPU type
(`first_test.csv`).

## Failures

- A trial fails if an output has the wrong length, the preemption counter moved, or
  the engine raised an error. A trial whose full generation does not outlast its
  one-token generation gives no decode step. Neither kind is analyzed.
- A configuration whose KV cache is too small fails. On 0.6.4.post1 the cache must
  have room for batch x (prompt + output) tokens.
- An engine that does not start, fails its heartbeat or graph check, or whose ranks do
  not match their GPUs' CUDA UUIDs, records its configurations as failed. So does an
  engine still running after 60 minutes, for the configurations it has not finished.
- A configuration with fewer than 4 good trials in a run is not used from that run.
- A run that fails the recovery rule, or the level check at TP 2, 4 or 8 of the 8B
  batch-1 cell, gets no F1 verdict.
- The analysis leaves out a run that refused to measure, or whose files do not match
  their hashes in the manifest.
- **One repeat.** A run that finishes but fails the T gate, the recovery rule or the level
  check in its 8B batch-1 cell, or lacks H or W there, is measured once more on a new pod
  (change 14). `l1_gates.py JOB --stage run` decides this. It prints which checks failed
  and no measurement, and it runs before anyone looks at the run's results. The repeat
  then replaces the first run in every result, whatever it shows, and Results lists both.
  If the repeat fails too, the cell has no F1 verdict, and the repeat's other results are
  used. If the repeat does not finish, or its files do not load, there is no third run:
  the cell has no F1 verdict and the first run's other results are used. A run that passes
  is never repeated.

| Event | What happens |
| --- | --- |
| The H100-A machine is not free | The job waits. H100-A goes to another host only after a new entry under "Changes after stage 1" that names it. F2 is descriptive if that host has another CPU. |
| RunPod has no pods of a type in stock | The job waits for stock. No run moves to another provider. |
| No host for another pod type within 48 hours | That pod type is reported as not run. The others go ahead. |
| Environment build or weight download over 45 minutes | The pod is deleted and the job moves to another data center. This is not an attempt. |
| An environment build or weight download fails outright | This counts as an attempt, and the run is repeated once on a new pod. |
| vLLM 0.35.0 fails to build on H100-A twice | That H100-A run is launched again with 0.6.4.post1 only (`--version v064`). F3 and F4 use the runs that have 0.35.0, and are reported as not run if none has. |
| vLLM 0.35.0 builds but its engines do not start | Those configurations fail in that run and the run goes on. F3 and F4 use the runs that have 0.35.0. |
| A trace copy fails | It is recorded. The summaries are already copied, and the chain goes on. |
| The runner on the pod fails | One repeat on a new pod. A second failure leaves the pod type with one run, and its verdicts are "undetermined". A failed engine inside a run that finishes is not a failed run. |
| A pod could take the spend past the stop, or its provider's balance does not cover it | That pod is not created. Each check uses the pod's cost at its time limit. |
| Spend reaches the stop | Stop and report what has run. |

## Stages

1. **Stage 1.** This README, the two plans, the predictions, and the analysis with its
   tests, committed and pushed before any paid run.
2. **L1, a rehearsal** on one 2x H100 SXM RunPod pod with NVLink and a CUDA 13 driver
   (`l1-plan.json`): Llama-3.1-8B at TP 1 and 2 and Llama-3.1-70B at TP 2, on both
   versions, with every block type. TP 2 takes the place of TP 8 for the controls. L1
   prints only gate pass or fail, and its measurements never enter the results.
   `../../scripts/tp_followup/l1_gates.py` checks that:
   - both environments build;
   - every expected process has a heartbeat on each version, and every measured
     engine ran its heartbeat check;
   - span counts match the engine's own step count, and no generation has probe
     errors;
   - the recovery rule and the level check pass on 0.6.4.post1;
   - T is within 1% of the client's step time on every configuration without a knob, and
     every configuration has its trials and span generations;
   - rank 0's step from E to Z agrees with vLLM 0.35.0's iteration timer within 1%
     in mean;
   - the plugin on or off (`VLLM_PLUGINS=""`, in four engines in the order on, off,
     off, on) and the sampler on or off (in alternating trials) each change the step
     by less than 1%;
   - profiles summarize on the machine;
   - the launch call is timed in every configuration (added with change 12);
   - the bandwidth probe runs on every GPU in each environment, and the collectives
     benchmark at each degree;
   - the probe, copy-back and self-deletion work.

   A failed gate means a fix and another L1. **I departed from this once.** The third L1
   failed the plugin overhead gate (1.35% against the 1% limit), and I went on to stage 2
   and the pilots ("Rehearsals and pilots" has the reason).
3. **Stage 2.** The harness, plugin and launcher, with a dated note of every change since
   stage 1, committed and pushed before the pilots.
4. **Pilots.** One short pilot per pod type, with the 8B configurations at TP 1 and 8
   (`pilot-runs/`). The pod's CPU and driver checks must pass, and
   `l1_gates.py --stage pilot` checks that:
   - the pod type's environments build;
   - every expected process has a heartbeat;
   - the recovery rule and the level check pass on 0.6.4.post1, at TP 1 and 8;
   - T is within 1% of the client's step time on every configuration without a knob, and
     every configuration has its trials and span generations;
   - profiles summarize on the machine;
   - the bandwidth probe runs on every GPU, and the collectives benchmark at TP 8;
   - the copy-back and self-deletion work.

   Pilot measurements never enter the results.
5. **A fourth L1** with the final code, because change 12 adds a measurement to the probe.
   If only the plugin overhead gate fails again, the declared runs go ahead and the
   results give the size of the overhead. Any other failed gate means a fix and another L1.
   The fourth L1 failed the recovery rule because its host slowed down, and the code has
   nothing to fix for that. It is measured once more with the same code (change 15). If the
   repeat fails any gate but the plugin overhead, no declared run starts until I have changed
   the method. The repeat passed every other gate and failed the plugin overhead, so the
   declared runs go ahead.
6. **Declared runs**, in the order A100, H200, H100-B, H100-A (change 16), except that
   H100-A does not wait for the repeat of H100-B run 2 and the two may run at the same time
   (change 20). Each run is checked with `l1_gates.py --stage run` before the next one
   starts. That also covers
   the launch call on A100 and H200, where the declared runs are the first to time it.
   H100-B run 1 failed the recovery rule (`h100-b-20261216T153506Z-run1`). At TP 8 the GPU
   sleep moved H by 0.103 ms, over the limit of 0.1 ms. The other delays at TP 8 came back
   0.09 to 0.10 ms short, so the two zero-delay configurations were about 0.1 ms slow there.
   Change 14's one repeat replaces the run. The repeat, on other GPUs, failed the rule too
   (`h100-b-20261216T164603Z-run1`). The 1.0 ms worker delay at TP 8 came back as 0.895 ms,
   under the limit of 0.9 ms, and the other delays were within the rule. There is no third
   run. Run 1's 8B cell has no F1 verdict, which H100-B never had because it is
   descriptive, and the repeat's other results are used.
   H100-B run 2 failed the recovery rule as well (`h100-b-20261216T175736Z-run2`), on the GPUs
   of run 1's repeat. At TP 8 the 1.0 ms driver and worker delays came back as 0.886 and
   0.874 ms, and the GPU sleep moved H by -0.120 ms. Change 14's one repeat replaces it.
   The repeat, on other GPUs, failed the rule too (`h100-b-20261216T202138Z-run2`). The
   1.0 ms worker delay at TP 8 came back as 0.857 ms, and the other delays were within the
   rule. There is no third run, and the repeat's other results are used. The two H100-B
   runs used are run 1's repeat and run 2's repeat, on different GPUs. In all four finished
   runs the driver and worker delays at TP 8 came back short, by 0.01 to 0.14 ms.
   In the A100 and H200 runs and the H100-A pilot, no delay at TP 8 came back more than
   0.065 ms off, and the sleep moved H by at most 0.041 ms.

GitHub's [activity log](https://github.com/prawalpokharel/cs249r_book/activity?ref=feat/mlsysim-tp-decode)
for this branch has the time of every push.

The rehearsals and pilots have cost about $268. The eight declared runs should cost $330 to
$410, from the pilots' times and prices. The extra A100 run of change 22 should add about $16.
The stop is $1,200. Any change after stage 2 is committed and pushed before the next
run, with its date and reason, under "Changes after stage 1".

## Changes after stage 1

The plans, the predictions and every numeric limit are as declared, except for the two
changes in bold. I made both after seeing the pilot result they fix. Dates are UTC. Longer
accounts of changes 1 to 11 are in this file at commit `5e7df87360`.

| | Date | Change | Why | Effect on the rules |
| --- | --- | --- | --- | --- |
| 1 | 12-12 | A span generation uses its longest run of consecutive decode steps | vLLM 0.35.0 can run a decode step for part of a batch between two prefill chunks | None. The steps left out are counted (`stray_decode_steps`) |
| 2 | 12-12 | The GPU sleep starts after the graph launch call has returned | It overlapped the GPU's wait for that call and came back 0.2 ms short | None |
| 3 | 12-12 | Profiles run last in each engine | Every configuration measured after a profile had been slower on 0.6.4.post1 | None |
| 4 | 12-12, 12-15 | The launcher waits for stock, and refuses to start on battery power | It stopped when no host was free, and a run was lost when the Mac slept | None |
| 5 | 12-15 | H is T - G from one set of generations, and the T gate compares T with the client's time for the same generations | H had mixed two sets of generations, between which the GPU part changed by 1 to 3% | The definition of H changed. The 1% limit did not |
| 6 | 12-15 | **The GPU sleep's change in G may be off by another 2% of G** | The A100 pilot's sleep at TP 1 came back at 1.16 of its length | **Loosens a declared rule** |
| 7 | 12-16 | **The recovery rule compares medians over the generations** | One slow generation made a 1.0 ms delay in the H100-B pilot come back at 1.185 | **Loosens a declared rule.** The results keep the means |
| 8 | 12-16 | Gates fail on lost data, H needs a recorded knob check, and missing data is named in the results | A review found cases where lost data passed | Stricter |
| 9 | 12-16 | The launcher leaves out a data center after a wrong CPU there | It kept getting the same CPU | None |
| 10 | 12-16 | H100-A runs on the first test's Vast.ai machines | RunPod had no H100 host with the first test's CPU | The device gaps mix in the platform, so each is also given against H100-B |
| 11 | 12-16 | A correction to change 7's reason | See "Slow generations" below | None |
| 12 | 12-16 | The launch call is timed, and F1 and the device gap need the same answer with H and with H + W | H left out this host time, 0.28 to 0.79 ms at TP 8 with the profiler running, and by a different amount on each GPU type | Stricter |
| 13 | 12-16 | F1 and the device gap add a declared error to each draw | The intervals came from one engine start and were too narrow | Stricter |
| 14 | 12-16 | A finished run that fails its checks is repeated once | No rule covered it | New rule |
| 15 | 12-16 | The fourth L1 is measured once more with the same code | Its host slowed down and it failed the recovery rule ("Rehearsals and pilots") | None. This is change 14's one repeat, for a rehearsal |
| 16 | 12-16 | H100-A runs last, after A100, H200 and H100-B. It was first | The Vast.ai account does not have the credit for an H100-A run yet | None. Each run has its own pod, and no rule uses the order of the pod types |
| 17 | 12-16 | The launcher can be limited to named data centers (`--centers`). The H200 runs use US-GA-2, where the pilot ran. H100-B run 2 uses AP-JP-1 or AP-IN-2, where run 1 and its repeat downloaded fast | The first H200 pod, in EUR-IS-4, was still downloading vLLM at the 45-minute limit and measured nothing. A new launcher did not know to avoid it | None on the rules. It made one machine for both H200 runs more likely, and they did have the same one ("Limits"). The same can happen with H100-B |
| 18 | 12-16 | One extra run each of A100 and H200, on another machine ("Machines") | The two declared runs of each type had one machine, so they could not show how much the result differs between machines | None. The extra runs enter no verdict |
| 19 | 12-16 | H100-A runs on machine 160176 only. 160308 was the second choice | 160176 ran F2's main configuration in the first test, and the pilot ran there. On 160308, F2 would have compared two machines | Stricter |
| 20 | 12-16 | H100-A run 1 starts before the repeat of H100-B run 2, and the repeat may run at the same time as an H100-A run | No H100-B host was in stock from 19:08 to 20:17 UTC. By 20:20 UTC all 8 GPUs of 160176 were free, and H100-A can run nowhere else (change 19) | None. Each run has its own pod, the two are on different providers, and no rule uses the order. H100-A run 1 is still checked before run 2 starts |
| 21 | 12-16 | The two extra runs of change 18 are not run | RunPod had $23.41 left, and the two runs need about $50. I decided this during H100-A run 2, before reading any result | None. They entered no verdict. The A100 and H200 results come from one machine each ("Limits") |
| 22 | 12-17 | The extra A100 run of change 18 is run after all. The H200 one is not | RunPod has $23.41 left after the last declared run. That covers the A100 run and not the H200 one | None on the verdicts, which it does not enter. I had read the results by then, so it is weaker evidence than a declared run. The checks, the plan and the code are those of change 18 |

I decided on change 18 while H100-B run 2 was being measured. Of the finished runs I had read
which checks passed, how much of each added delay came back, and the machine's details. I had
not read any step time, share or device gap.

Changes 12 to 14 came out of a review of the whole test before the declared runs. I made
them without reading the pilots' shares or device gaps. The review also removed an unused
option that let H100-A run on another CPU, and made two scripts refuse to overwrite
committed results when the raw data is missing.

- **Change 2.** X - L includes the launch call. I tried recording L after it, but Gm would
  then have been about 6% under the profile's forward span and failed the level check. L
  is where stage 1 put it, and change 12 measures the call.
- **Change 3.** In the third L1 and the pilots of A100 and H100-A, the repeated zero-delay
  configuration is within 0.03 ms of the base in H at every degree. In the H100-B and H200
  pilots it is 0.09 ms above and 0.13 ms below at TP 8, with no common direction.
- **Change 6.** Apart from the sleep, the A100's forward ran about 1.6% slower in the sleep
  configurations. At TP 1 the forward takes 10.2 ms, so that is 0.16 ms. The likely cause
  at TP 1 is the sleep's own setup. There the graph's first kernel starts early in the
  launch call, and a step with a sleep keeps the GPU waiting until the call returns. In
  the pilots' other 0.6.4.post1 profiles the GPU starts only after the call, so this does
  not explain the same slowdown at TP 8.
- **Change 10.** The pilot's GPUs have the UUIDs of the GPUs in the first test's four 70B
  runs. The CPU, core count, memory and NVIDIA driver (595.112.13) are the same too.
  Later on 12-16 a RunPod machine in EUR-NO-2 did have this CPU. It came up for H100-B, which
  does not take it, so it was deleted before any measurement. H100-A runs on Vast.ai as
  planned, because its pilot ran there and F2 needs the first test's machine.

**Slow generations.** A span generation is called slow when its host time is at least
0.1 s over the median of its configuration, in total over its steps. The seven L1 and
pilot runs before the fourth L1 have 48 among 1,643 generations, each with 0.14 to 0.81
s extra. At batch 64 they come at regular intervals, so a cause inside the engine, such
as Python's garbage collection, is more likely than a busy host. I have not tested that.
They are part of the host time, so the results keep them in the means and count them in
`steps.csv`.

## Rehearsals and pilots

None of these measurements enters the results. `pods.csv` lists every pod with its
machine, CPU, time and cost, and `gates.csv` has every gate of the finished runs.
`../../scripts/tp_followup/records.py` writes both from the launcher's records.

| Run | Date | Where | Cost | Gates |
| --- | --- | --- | --- | --- |
| First L1 | 12-12 | RunPod US-MO-1, 2x H100, Xeon 8470 | $25.12 | 9 of 11. The T gate and the recovery rule failed (changes 1 to 3) |
| Second L1, first try | 12-12 | RunPod US-NE-1 | $2.00 | Stopped by its own check of the stream wait, which had a bug |
| Second L1, second try | 12-12 | RunPod US-NE-1 | $32.09 | No data. The Mac that ran the launcher slept, and the pod deleted itself |
| Second L1 | 12-15 | RunPod US-NE-1, 2x H100, Xeon 8470 | $25.00 | 9 of 11. The same two failed (change 5) |
| Third L1 | 12-15 | RunPod US-MO-1, 2x H100, Xeon 8470 | $25.05 | 10 of 11. The plugin overhead failed |
| A100 pilot | 12-15 | RunPod US-MD-1, EPYC 7742 | $15.55 | 6 of 7. The launcher did not ask for the self-deletion, which it now does. It passed under the rule of change 6 |
| H100-B pilot | 12-15 | RunPod EUR-IS-3, Xeon 8468 | $20.97 | 7 of 7 under the rule of change 7 |
| H200 pilot | 12-16 | RunPod US-GA-2, Xeon 8568Y+ | $23.76 | 7 of 7 |
| H100-A pilot | 12-16 | Vast.ai 160176, Xeon 8462Y+ | $32.99 | 7 of 7 |
| Fourth L1 | 12-16 | RunPod US-MO-1, 2x H100, Xeon 8470 | $24.96 | 11 of 12. The recovery rule failed (change 15) |
| Fourth L1, repeat | 12-16 | RunPod US-MO-1, 2x H100, Xeon 8470 | $24.96 | 11 of 12. The plugin overhead failed |
| 17 other pods | 12-16 | RunPod, for H100-A and H200 | $15.09 | 16 had a CPU the plan does not take, and one lost its upload. Nothing was measured |

- **Plugin overhead.** The third L1 gave 1.35% on 0.6.4.post1 at TP 1. The GPU ran the same
  step at one of two speeds, about 7.15 or 7.03 ms, and could switch while an engine ran.
  The engines without the plugin were mostly at the faster speed. At the same speed the
  plugin adds about 0.2%. The first two L1 runs passed this gate.
  The fourth L1 passed it too, and its repeat missed the limit at TP 2 on 0.35.0, where the
  step was 2.0% shorter with the plugin on. This is again the GPU's two speeds. One engine
  with the plugin ran at 3.96 ms a step, the other at 4.14 ms, and the two without it at 4.13
  ms. In every L1 run some engine switched speed while it ran, sometimes with the plugin and
  sometimes without it. At the same speed the plugin adds about 0.2% here too.
- **The A100 pilot** also measured TP 2 and 4, because the launcher did not send the pod
  its list of configurations. It now does.
- **The pilots' probe** had no launch timer. They are not repeated, because change 12 adds
  two clock readings around a call the probe already wrapped, and the fourth L1 timed the
  call in every configuration.
- **The fourth L1's host.** At TP 2 the GPU sleep moved H by 0.139 ms, over the limit of
  0.1 ms. The sleep itself came back at 1.01 of its length, and every injected delay
  passed. The time from a step's entry to its launch call has no GPU work in it, and on
  rank 0 it was 14% longer in the sleep's generations than in the base's. This was not a
  few long pauses, because the fastest 5% of the steps were 8% slower and the median 12%.
  In the third L1, with the same order of work on the same CPU model, that time was 2%
  shorter. The likely cause is other work on the machine, because the pod had 2 GPUs and
  52 of the machine's 208 CPU threads. I could not see that work, so this is not confirmed.
  In the repeat the sleep moved H by 0.058 ms at TP 2.
  The declared runs rent all 8 GPUs. The four pilots did too, with every CPU thread of
  their machines, and there the sleep moved H by at most 0.018 ms.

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

## Limits

- Llama in fp16 on one node, with two vLLM versions. TensorRT-LLM, other precisions
  and multi-node TP are outside this test.
- vLLM 0.35.0 changes many things at once (asynchronous scheduling, compiled graphs,
  attention backends, AllReduce). F3 compares the engines under the same settings,
  and the kernel categories, H and G show where the time moved.
- Two runs per pod type. The H200 device gap is likely to be undetermined.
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

## Results

Not run yet.
