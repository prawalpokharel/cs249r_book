# History of the tensor-parallel decode follow-up

Every change to the rules after they were first written, and the rehearsals. A section name in
quotes is in this file, in `RULES.md` or in `RESULTS.md`.

## Changes after stage 1

The plans, the predictions and every numeric limit are as declared, except for the two
changes in bold. I made both after seeing the pilot result they fix. Dates are UTC. Longer
accounts of changes 1 to 11 are in `README.md` at commit `5e7df87360`.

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
| 21 | 12-16 | The two extra runs of change 18 are not run | The credit left did not cover the two runs, which need about $50. I decided this during H100-A run 2, before reading any result | None. They entered no verdict. The A100 and H200 results come from one machine each ("Limits") |
| 22 | 12-17 | The extra A100 run of change 18 is run after all. The H200 one is not | The credit left after the last declared run covers the A100 run and not the H200 one | None on the verdicts, which it does not enter. I had read the results by then, so it is weaker evidence than a declared run. The checks, the plan and the code are those of change 18 |
| 23 | 12-17 | The README is shorter, `RESULTS.md` has the details, and `typical_steps.py` and `layer_cost.py` are new | Independent reviews of the results found claims that were too broad, results that were missing, and a wrong reason for H100-B's failed checks | None. `analyze.py` and its output files are unchanged. I chose the analyses marked "after the results" after reading the data |
| 24 | 12-17 | The extra A100 run of change 22 is not made | From 01:43 to 03:25 UTC one machine was free, and it did not pass the machine checks | None. `other-runs/` does not exist, so `other_machines.py` has no input and its `--check` fails |

**Where the analysis differs from the rules.** The reviews found two cases in which `analyze.py` does
not follow `RULES.md`. Neither happened, so no result depends on them, and I left the code as it was
for the declared runs.

- If a repeat does not finish, the rules use the first run's other results. The code can use the
  unfinished repeat. All ten declared runs finished.
- If one of the five trials of a delay configuration fails, the rules still allow the check. The code
  counts the check as failed, which is stricter. No trial failed.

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
