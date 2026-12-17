# Changes, runs and checks of the tensor-parallel decode test

Moved here from `README.md` on 2026-12-17 with only its references changed. A section name is in this
file, in `RESULTS.md`, in `README.md` or in `RULES.md`.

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

## Runs and checks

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
verdicts are not part of the cell verdicts in `RESULTS.md`. The fitted a is 3.12 to 3.18 ms at
batch 1, 4.11 to 4.16 ms at batch 16 and 6.30 to 6.37 ms at batch 64. On RunPod the same
cells give 2.93 to 3.02, 3.80 to 3.85 and 6.01 to 6.15 ms. The Modal CPU loop took
0.54 s, against 0.66 to 0.68 s on the RunPod H200 pods.
