# Part C history

This public copy leaves out account balances, account details and notes on budget approvals. The rest is unchanged.

## 2026-12-19, plan

- PLAN-C.md revision 1 was written, reviewed once by an independent reviewer, and revised to revision 2. The plan uses Runware Serverless for A100, H100 and B300, and RunPod for H200, B200, L4 and one cross-provider A100 and H100 session each.
- SemiAnalysis confirmed by email that the InferenceX data, which includes the uBenchX bandwidth values used in question 1, is covered by Apache 2.0, with credit.

## 2026-12-19, code

- Wrote `plan.json`, `grid.py`, the GPU suite (`suite/`), `predict_c.py`, `analyze_c.py`, `v4.py`, `launchlib.py`, both launchers, the container files and the tests.
- Datasheet dense rates in `plan.json` were read from NVIDIA's pages on 2026-12-19. For B300 fp8 the HGX table gives 4.5 PFLOPS per GPU and the Blackwell Ultra blog gives 5. Both are recorded.

## 2026-12-19, code reviews

Two independent reviews ran: one of the measurement and analysis code, one of the launchers, server and container.

- **Measurement review.** The blocker: the timing method was chosen from host wall time, so a host-bound short kernel could be timed with events and read up to 10 times too slow. Fixed:
  - The kernels' profiled device time now picks the method.
  - The SDPA backend context is entered once per point.
  - Graph replay counts are sized from the replay time.
  - Every point stores its profiler device time, and 18 declared points are timed both ways in every session.

  Also fixed:
  - Cold-cache rotation now exceeds 3 times L2 for fp8 and attention.
  - The telemetry window is the timed loop, and missing telemetry counts as unknown, never clean.
  - M = 768 is in a Q4 group.
  - A per-instance table was added.
  - BabelStream uses its fastest iteration.
  - Knee fits are counted by kind.
  - A sticky CUDA error keeps the unit's partial results.

  A re-review confirmed the fixes. It added `TEARDOWN_CUPTI=0`, a filter to kernel, memcpy and memset device activities, and a short second-method graph run.
- **Launcher review.** Three blockers were fixed:
  - Runware kept starting sessions after a voided one.
  - RunPod pods could not find `nvcc` over SSH.
  - A repeat source upload failed with 409.

  Nine billing and integrity items were also fixed, among them stop retries while an app initializes, queue cancels before every resume, pass counts other than the plan's going to the pilot folder, and a pod guard when no run starts. `launch_runware.py run` now requires `--min-balance`, a balance floor that caps total spend.
- 149 tests pass on the Mac with CPU PyTorch, and ruff is clean.

## 2026-12-19, freeze

- **Frozen at 2026-12-19T20:01:53Z, before any GPU run.** The SHA-256 hashes of the plan, code, container files, tests and registry predictions (5,062 points, written by `predict_c.py` from the archived MLSys·im 0.3.3 source) are in `FREEZE.sha256`. The plan text, PLAN-C.md revision 3, has SHA-256 407ca8dd5a6260846848db6549f66073b5a523523ba102b6582368b13f8ca4e6.
- Part A's `study/FREEZE.sha256` still verifies.

## 2026-12-19, pilot

- **A100 smoke, attempt 1 (20:03 to 20:05 UTC).** The Runware image build failed in `setup.sh`: pip searched PyPI only, and `torch==2.13.0+cu129` is published only on PyTorch's index. No worker started and nothing was billed. The launcher stopped as designed.
- **Fix and refreeze at 2026-12-19T20:06:19Z.** `setup.sh` now passes pip the same two indexes the lock was compiled with. That is the only changed file in `FREEZE.sha256`.
- **A100 smoke, attempt 2 (20:06 to 20:36 UTC).** The launcher waited 30 minutes for the app to become active, and it read stopped throughout. The app's only build was the failed one from attempt 1. An app with no ready build has no image, so a resume cannot make it active, and the launcher never sent the new source. No worker was provisioned and nothing was billed.
- **Fix and refreeze at 2026-12-19T20:38:34Z.** Before reusing an app, `ensure_app` checks for a ready build. With none, it deletes the app and creates it again. A test replays this case. The changed files are `launch_runware.py` and `tests/test_launch_runware.py`.
- **A100 smoke, attempt 3 (20:38 to 21:09 UTC).** The app was deleted and created again, the image built, and a worker started on an A100. It never became ready. Runware's worker logs show its own startup code calling `getpass.getuser()`, which failed with "getpwuid(): uid not found: 10001" because the image runs as UID 10001 with no passwd entry. The worker restarted 14 times. The watchdog counted only changes of status, so it saw one unhealthy event and aborted after the 20-minute no-progress limit. The session is voided. Runware billed $0.81 (19.4 GPU minutes).
- **Fixes and refreeze at 2026-12-19T21:13:53Z.**
  - `container/Dockerfile` creates user `mlsysim` with UID 10001 and a home folder it owns, and sets HOME, USER and LOGNAME.
  - `launch_runware.py` reuses an app only when it was built from the same source and has a ready build. Otherwise it deletes and creates it, so a crashing image is never resumed. The watchdog counts each restart of an unhealthy worker (its `statusOccurredAt` moves) and also aborts when a worker reads unhealthy for 5 minutes.
  - Four new tests in `tests/test_launch_runware.py` cover these cases. 154 tests pass.
- **A100 smoke, attempt 4 (21:14 to 21:36 UTC).** Counted: 36 tasks on one A100-SXM4-80GB, GPU hash b07d3a16f7fee472, about 0.24 GPU hours and $0.59. No point had an error, a graph capture error or a profiler error. NVML worked (driver 620.70.10, 500 W limit), the bf16 GEMM and SDPA checks passed, and BabelStream ran. The platform string shows gVisor (Linux 4.19.0-gvisor). The run is in `pilot-runs/runware-a100-20261219T212112Z-1`.
- **Finding: event timing is inflated under gVisor.** Every point has the profiler's device time, so each events-timed point could be checked against it. Measured over device time: 3.10 at 57 µs (attention prefill S=512), 2.43 at 69 µs, 1.40 to 1.48 at 112 to 150 µs, 1.04 to 1.06 at 543 µs, and 0.94 to 1.00 from 4.1 ms up. The compare points showed the same: prefill S=512 measured 165 to 177 µs with events and 56 µs with a graph, against 57 µs of device time. Graph replays matched device time at every size (0.77 to 0.87 of it, since the profiler adds a little). Each event-loop iteration costs about 100 to 170 µs of host time under gVisor, so the GPU waits on the host. 462 of the 652 A100 points fall between 50 µs and 5 ms by the registry predictions, so most of the grid would have been affected.
- **Change and refreeze at 2026-12-19T21:42:05Z.**
  - `plan.json`: `short_kernel_s` from 5e-05 to 5e-03, a new `graph_replay_min_s` of 5e-03, 6 compare points near 5 ms on every device (24 in all), and a `line_note` with the numbers above.
  - `suite/timing.py`: a graph captures enough launches for `graph_replay_min_s` of device time, at most 100 and at least the number of operand copies. Kernels at or under 50 µs still get 100 launches, as before.
  - `tests/test_timer_logic.py` covers graph sizing at the four measured sizes and the copy floor. 159 tests pass.
  - `README.md` and PLAN-C.md (revision 4, SHA-256 76a14053ba0fb38e9ab5e97f664196826ecf303d1d85d335733d8af3a1e1ebba) describe the new line.
  - No registry prediction changes, because the predictions do not depend on the timing method. Part A's freeze still verifies.
- **A100 smoke, attempt 5 (21:42 to 22:05 UTC), with the 5 ms line.** 36 tasks, no errors, $0.59. Graph timing now matched the profiler's device time across the middle range: 0.98 at 57 µs (3.10 with events before), 0.97 to 1.05 from 111 µs to 4.2 ms. The worker ran on the same node and the same GPU as attempt 4, so the verdict was "repeat". Smoke mode uses 4 graph launches, so the launch counts in this run are not the full-session ones.
- **Change and refreeze at 2026-12-19T22:08:46Z.** Runware does not let a user pick the GPU, and two sessions in a row got the same one. A repeat was only found when a session ended, so each would have cost a full session. `launch_runware.py` now gives a main session the GPU hashes of the device's counted sessions, and the session stops at its first result (the env unit) when the hash matches one. It is recorded as a repeat with `stopped_early`, which uses the same session budget as before. Pilot sessions still run in full. Two tests cover this, and 160 tests pass.
- **A100 full pilot, attempt 1 (22:09 UTC).** The source was unchanged, so the launcher reused the stopped app for the first time. It sent the resume and the first task one second apart, and Runware refused the task with 409 "app does not accept task invocation while stopped". The session was voided at once. No worker started and nothing was billed.
- **Fix and refreeze at 2026-12-19T22:12:59Z.** `resume_app` now waits out a stop in progress, sends the resume, and waits until the app reads active before any task is sent. The test fake now refuses a task while the app is not active, and after a resume it reads initializing for a set number of polls. A new test covers the case. 161 tests pass.
- **A100 full pilot, attempt 2 (22:13 to 23:19 UTC).** 36 tasks and 1,956 points (652 per pass), with no point error, graph capture error or profiler error. 1.10 GPU hours and $2.74. It ran on the same GPU as the two smoke sessions, so the verdict was "repeat". Passes took 19.7, 19.6 and 19.7 minutes. Timing over the profiler's device time (5th, 50th and 95th percentile): graphs under 50 µs 0.88, 0.98, 1.16. Graphs from 50 µs to 1 ms 0.99, 1.01, 1.06. Graphs from 1 to 5 ms 1.00, 1.00, 1.02. Events from 5 ms up 1.00, 1.01, 1.25. The events points near 1.25 are the large square GEMMs (16384, and tf32 at 8192). The power cap was active through their whole timed window, with SM clocks of 1,250 to 1,310 MHz against 1,410, so the profiler's few calls ran before power settled. No point had a thermal or hardware slowdown flag. A dry run of `analyze_c.py` on a scratch copy marked as counted wrote all outputs with no problems: sustained read 1,769 GB/s (0.87 of the registry's 2,039), bf16 η 0.89 against the datasheet, and GEMM knees at M of 146 to 174.
- **B300 smoke (23:29 to 23:54 UTC).** Counted, $3.62, GPU "NVIDIA B300 SXM6 AC" (capability 10.3, 148 SMs, 1,100 W limit). The bf16 and fp8 GEMM checks, the SDPA check and BabelStream passed. The worker took 8.5 minutes from the session start to its first task. **The profiler recorded no kernel activity on any point**, with no error, so `kernel_s` was missing everywhere. The timer then fell back to wall time, which is host-bound under gVisor, and timed 87 of 90 points with events. For example, the fp8 QKV GEMM at M=1 read 173.5 µs, against 12.4 µs on the H100. CUPTI 12.9.79 is the newest CUDA 12.9 release, and the A100 and H100 profiled normally in the same sandbox, so this looks like gVisor's GPU proxy not passing CUPTI activity through on capability 10.3.
- **H100 smoke (00:02 to 00:24 UTC).** Counted, $1.43, GPU "NVIDIA H100 80GB HBM3" (700 W limit). All checks passed, fp8 profiled normally (cuBLAS nvjet kernels), and graph timing read 1.01 to 1.03 of device time. The worker waited for capacity and took 11 minutes to its first task. Runware usage after the pilots: $9.84.
- **Changes and refreeze at 2026-12-20T00:29:58Z.**
  - `suite/timing.py`: when the profiler gives no device time, `graph_probe` measures it from short graph replays. The launch count grows until one replay takes at least `probe_min_s` (1 ms) or reaches the graph cap, so the host's launch cost stops counting. The value is stored as `probe_s` and picks the method. Wall time is used only if capture fails too.
  - `plan.json`: `probe_min_s` and a `probe_note`.
  - `analyze_c.py`: `timing_check.csv` reports `probe_s`.
  - `launch_runware.py`: `SESSION_HOURS` from 1.25 to 1.5. The A100 session took 1.11 hours, and H100 and B300 sessions project to about 1.45 and 1.57 hours with their fp8 units and slower worker starts. The watchdog limit becomes 1.95 hours. The bound per session becomes 2.3 hours times the price: A100 $5.75, H100 $9.09, B300 $20.70.
  - Tests: the fake GPU now has a host cost per graph replay. New tests cover the probe at 5 µs, 57 µs, 543 µs and 7 ms with no profiler data, and a probe whose capture fails. 166 tests pass.
- **Budget redone and parallel groups (refreeze at 2026-12-20T01:46:35Z).** The budget was redone from the pilots, and the Runware cap went from $93.26 to $120. The estimate is $89.83 with the pilots, and the bounds are $121.42 for the planned sessions. Sessions now run in parallel groups, because Runware gave one A100 to three sessions in a row.
  - `launch_runware.py`: `--parallel N` and `--slot k`. Each slot uses its own app (`mlsysim-c-<device>-s<k>`), so each session has its own worker and GPU. Each launcher checks N bounds against the floor. Slot k runs only if at least k sessions are left. The app state file is updated under a lock. `stop --slots` stops slot apps.
  - A session that ends with no charged worker and no GPU hash is recorded as `no_gpu`. It measured nothing and uses none of the device's sessions, so a slot Runware cannot place does not take a later session's place.
  - `plan.json` and the README point to PLAN-C.md revision 5. 174 tests pass.
- **Main sessions started (2026-12-20, from 01:47 UTC).** The A100 and H100 groups ran as four parallel slots each, beside a B300 smoke session that checked the graph probe. The four A100 slots reported four different GPU hashes, and so did the four H100 slots. A100 slot 1 had the GPU of all three A100 pilots. H100 slot 1's first build failed with `base-image-unreadable`, because Runware could not pull `nvidia/cuda` or `uv` while nine builds started together. No session had started, so nothing was spent, and its rerun at 02:11 built and ran.
- **B300 probe check (01:57 to 02:26 UTC).** Pilot, $4.33, the same B300 as the first smoke session (so recorded as a repeat, which a pilot ignores). Every timed point had `probe_s` and none had `probe_error`. The method split was 84 graph and 6 events, against 3 graph and 87 events before. On the six 11 ms points the probe agreed with the CUDA event medians to within 0.5%. Points that wall time had put near 150 µs now read 3 to 45 µs, close to the H100's profiler times for the same shapes, and the large GEMMs ran 2.1 times faster than on the H100. Smoke graphs are capped at 4 launches, so some small points still include host time. Full sessions size graphs for 5 ms.
- **A100 and H100 groups (01:59 to 03:44 UTC).** All eight sessions were counted, each with all three passes, on eight different GPUs.
  - A100: 1.16 to 1.17 GPU hours each, $11.65 in all.
  - H100: 1.50 to 1.54 GPU hours each, $24.08 in all.
  - Runware's usage ledger read $50.03 after them, with the pilots and the B300 check.
- **B300 group started at 03:44 UTC.** Three slots. Nothing else was running.
- **B300 group (03:44 to 05:50 UTC).** All three sessions were counted, each with all three passes, on three different GPUs.
  - Slot 1 took 1.62 GPU hours ($14.55). Its app was already built, so its worker was ready in 30 seconds.
  - Slots 2 and 3 took 1.91 and 1.88 hours ($17.18 and $16.93). Their workers took 7 minutes to become ready, and their first results came 16 to 18 minutes after submission.
  - Slot 2 ended 1.4 minutes inside the 1.95-hour watchdog limit. B300 passes took about 30 minutes, against 24 on the H100, partly because every point also runs the graph probe. A later B300 session needs a longer limit.
- **Runware part done.** 11 counted sessions on 11 different GPUs: A100 ×4, H100 ×4, B300 ×3. Runware's usage ledger read $98.84 for the pilots and main sessions together, 19.4 GPU hours, under the $120 cap. Every app was stopped.
- **RunPod pilot (2026-12-20, 06:11 to 06:48 UTC).** $1.28 in all. The launcher left no pod behind.
  - **B200 smoke, Secure, US-TX-6.** Counted, 0.10 hours. Setup took 5 minutes. The bf16 and fp8 GEMM checks and the SDPA check passed. The profiler gave device time on every point, so the probe was not needed outside gVisor.
  - **L4, one full pass, Secure, EU-RO-1.** Counted, 0.51 hours. Setup took 3 minutes and the pass 26.4 minutes, so a three-pass session takes about 85 minutes, inside the 120-minute pod limit. 26 square-GEMM points had no profiler kernel, and the probe timed them within a few percent of their medians. Two decode points were skipped, as planned, because they need 32 GiB on a 24 GiB GPU.
- **RunPod main sessions, first part (2026-12-21, from 05:14 UTC).** The launchers ran two at a time: H200 beside H100, then A100 beside L4. Each launcher still ran one pod at a time and checked the balance before each pod. All sessions were on Secure Cloud with three passes, and every pod was deleted.
  - H200, EUR-IS-4: counted, 1.32 hours, $7.01.
  - H100, EUR-IS-3: counted, 1.29 hours, $5.68.
  - A100, US-MD-1: counted, 1.00 hours, $2.20.
  - L4, EU-RO-1: counted, 1.47 hours, $1.01.
  - L4, EU-RO-1 again: repeat, the same GPU as the session before it, 1.41 hours, $0.97. It uses the L4's one extra session.
- **Finding: the A100s have two power limits.** The RunPod A100 has a 400 W limit, which is the registry's TDP. All four Runware A100s have 500 W.
  - On the 16384 square GEMMs the RunPod card took 1.096 (tf32), 1.108 (fp16) and 1.111 (bf16) times as long as the Runware median. The Runware cards' mean SM clock was 1.094, 1.103 and 1.105 times as high, so the clock explains the gap. Every one of those points ran at the power cap.
  - fp32 ran at 1,410 MHz with no cap on both, and its times agree to 0.2%. Bandwidth agrees to 0.3% at the median.
  - The A100's square-GEMM η and knees therefore depend on the power limit. The results must show the 400 W and 500 W cards separately beside the pooled value. The frozen analysis was not changed.
  - H100 and H200 cards all have 700 W. The RunPod H100 agrees with the Runware median to 1.2% at the median for square GEMMs.
- **Third L4 session (09:26 to 10:52 UTC), US-MO-2.** Counted on a new GPU, 1.42 hours, $0.98. It was pinned to data centers other than EU-RO-1 with `--data-centers`. The L4 has now used its extra session, and one Community session is left. No pod was left.
- **Change and refreeze at 2026-12-21T10:54:53Z.** The repeated L4 session ran all three passes before the launcher saw that its GPU had been measured. On a B200 that would waste about $15. `launch_runpod.py` now reads the GPU hash from the first pass's env result at each poll. A session of the plan ends there when a counted session of the same device has that hash. It is recorded as a repeat with `stopped_early`, as on Runware, and its pod is deleted. Pilots still run in full.
  - The first version printed the hash without a newline, because the result files have none at their end. The shell test caught it before any pod ran.
  - New tests cover a repeat, a GPU counted for another device, a voided session's GPU, a pilot, and the poll line run in a real shell. 180 tests pass. Only the launcher and its tests changed, so every session so far used the same measurement code.
- **Left for RunPod:** B200 ×5, H200 ×4 and L4 ×1.
- **A100 power limits, checked further (2026-12-22).** The two groups were analysed separately in a scratch folder. The bf16 square-GEMM η is 0.815 on the 400 W card and 0.899 at the median of the 500 W cards. All 240 labelled A100 points agree with the registry in both groups. NVML gives 400 W and 500 W as each card's own default limit.
- **Modal tried and dropped (2026-12-22).** The aim was to run as many of the open sessions as possible on Modal. A launcher was written, and a B200 smoke session was tried. No container started, nothing was measured and nothing was billed. The launcher was removed from this folder, and the sessions run on RunPod as before.
- **Change and refreeze at 2026-12-22T16:09:18Z (PLAN-C.md revision 6, SHA-256 0074106580cb0512aaaaf39b76f15911599ae4c8f5ebe9734cb8ba6509e8e5f7).**
  - `plan.json`: two more A100 sessions on RunPod, added after seeing the power limits. They count whichever limit they draw, so no card is picked by its result. The three Community Cloud sessions move to Secure Cloud, because Community had no stock.
  - The launcher tests keep their own list of sessions, so they still cover Community Cloud. 180 tests pass. The measurement code and the predictions are unchanged.
- **Left for RunPod:** B200 ×5, H200 ×4, A100 ×2 and L4 ×1, $110.54 expected and $143.70 with 30%.
- **The last 12 RunPod sessions started at 2026-12-22T18:24:02Z.** The sessions run in six lanes at the same time. Each lane runs the frozen launcher one pod at a time, on a share of the launcher's own job list. The lanes change nothing in a pod. The first B200 request (`runpod-b200-20261222T182402Z-1`) was refused by RunPod because the machine was full. No pod was created and nothing was billed. That lane was restarted with a retry for this one refusal.
- **Added and frozen at 2026-12-22T18:26:59Z, before any of these sessions finished:** `power_split.py` and its test. It reports a device's cards in one group per NVML power limit, beside the pooled value, as PLAN-C.md revision 6 asks. It calls `analyze_c.py`'s own functions. On the first 16 sessions it gives the same A100 η values as the separate analysis of 2026-12-22. No other file changed.
- **Repeated GPUs on 2026-12-22.** Two sessions that started seconds after another ended in the same data center drew the same card: H200 `runpod-h200-20261222T194038Z-1` (EUR-IS-4) and B200 `runpod-b200-20261222T194418Z-1` (US-TX-6). Both ended at their first result and are recorded as `repeat`. Each used its device's one extra session.
- **Change of launch order, 2026-12-22T19:45Z.** To avoid more repeats, the last three B200 sessions were started while other B200 pods were still running, because two running pods cannot share a GPU. They were limited to data centers with no counted B200 session. The last H200 session was limited to data centers other than EUR-IS-4. The choice of data center used only the location and GPU hash of earlier sessions, and no measured result. The launcher, the plan and the measurement code did not change.
- **B200 `runpod-b200-20261222T182402Z-2` took 1.68 hours, against 1.32 for the B200 in US-TX-6.** Its profiler recorded no kernels for 397 of 2,601 GPU-timed points, spread over seven units. The graph probe gave the device time for all 397, as PLAN-C.md revision 5 sets out. Only the profiler cross-check is missing for those points. The session passed every check and counts.
- **All 12 sessions done (18:24 to 21:22 UTC, 2026-12-22).** B200 ×5, H200 ×4, A100 ×2 and L4 ×1 are counted, each with all three passes, on GPUs that no other session used. The one other H200 request (`runpod-h200-20261222T200504Z-1`) was refused because RunPod had no instance left. No pod was created for it. Both new A100s have a 400 W limit, so there are three 400 W and four 500 W cards. No pod was left running.

## 2026-12-22, final analysis

- **Run.** `analyze_c.py`, `power_split.py` and `v4.py` ran on the 28 counted sessions with every file in `FREEZE.sha256` unchanged, before and after. Part A's freeze also verifies. No code or rule was changed after this run. `RESULTS.md` has the numbers.
- **Data quality.** 69,240 timed points. No session has a point error. The only skipped points are 18 decode points on the L4 (6 per card) that need more memory than it has. The largest share of points flagged for a thermal or hardware slowdown is 0.57%, on one H100. No point has unknown telemetry. Leaving out the flagged points changes no reported value.
- **Finding: the profiler often drops kernels.** On 1,488 points the median time is more than 1.25 times the profiler's time. On most of them the profiler saw fewer kernels than were launched, for example 1 of 5 on every tf32 square GEMM on the L4, so its time per call is too short. It did this on 2,564 points in all. 1,487 of the 1,488 agree to within 15% with the other cards of the same device. Where the profiler saw every kernel, the median ratio over 56,976 points is 1.003 and the 99th percentile is 1.163. The profiler time is only a cross-check, so no result changes.
- **Finding: a copy inside a CUDA graph is slower on two devices.** Copies are short enough to be timed as graph replays on H200, B200 and B300. There a copy becomes a memcpy node of the graph. On H200 and B200 it runs 1.6 and 2.2 times slower than the same copy launched directly, by the profiler's time. The reported copy bandwidth on those two (2,773 and 2,930 GB/s) is therefore the graph's, and the direct copy reaches 4,301 and 6,418 GB/s. Reads and triads are ordinary kernels, and their graph times agree with the profiler. The copy feeds no other result: C1 and V4 use the read bandwidth.
- **Independent review of the write-up (2026-12-22).** A reviewer recomputed the numbers from the tables and raw records. The tables were right. `RESULTS.md` changed in these ways:
  - It gives the label result near the knee, which the declared test leaves out.
  - It says V4 is worse than the shipped inputs on TTFT, and gives a more careful reason for the TPOT gain.
  - It says that two attention points ran on cuDNN on H100, H200 and B200.
  - It says that the A100's power limit and provider cannot be told apart by the split alone.
