# History

All times are UTC.

## 2026-12-19, before the plan

- **Fetch.** Fetched InferenceX snapshot s1-20261219 with `fetch.py` (`manifest.json` has the hashes). Read its configuration fields to list the 429 fp8 configurations on registry devices and to find the run start times.
- **Exposures before the plan:**
  - One row outside the window was printed during scoping: H200, TensorRT-LLM, TP 2, 1k/1k, concurrency 4, dated 2025-10-29. It showed mean_ttft 0.34 s, mean_tpot 0.012 s, mean_itl 0.119 s and tput_per_gpu 314.
  - An independent reviewer, checking an earlier options note, computed rough ratios on 2025-10-29 rows at TP 1 with efficiency 0.5. The modeled decode step over mean_tpot was 0.52 to 0.69 at concurrency 4 and 0.32 to 0.47 at 64.
  - The uBenchX bandwidths were read while writing the plan. They are inputs. The predictions are compared with the serving measurements only.
- **Window, from the InferenceX and bench_serving histories:**
  - The last Llama-70B fp8 change before the window is InferenceX 15e4149ea8 (2025-10-03T00:20:32Z), which updated the AMD scripts.
  - The commits after it, up to 2025-10-10, touch:
    - schedules (b878a3f433, 2641930182, ad305da31a)
    - runner lists (7c91195c72)
    - B200 runner settings (dd7e38501e, 15b7c00b03 "removing persistent cache from b200")
    - the success-rate script (42e8e45afd)
    - other models (61256b2ea0, 0c3e531b67)
  - bench_serving changed its length draw on 2025-10-10 (ae8f5adc1e, normal), 2025-10-11 (cf15070d89, normal with a wider spread) and 2025-10-16 (d5584fff70, uniform from 0.2 L to 1.8 L). Its warmup was added on 2025-10-14.
  - GitHub no longer has the October 2025 Actions runs, so the runs' end times cannot be checked. The window therefore ends at the start of 2025-10-10, 20 hours before the first change.
- **Code and tests.** `predict.py` and `analyze.py` written. The tests pass, and the analysis tests use synthetic measurements only.
- **Blind predictions.** `predict.py` wrote the blind predictions (out/predictions.csv). MLSys·im labels every decode step memory-bound, so a bottleneck-label comparison was dropped from the plan.
- **Independent review of the draft (before any comparison).** A reviewer read the plan, code and histories under the same blindness rule and reported no metric values. Changes made from it:
  - Targets changed from mean_ttft and mean_tpot to median_ttft and median_tpot. The history responses have no mean fields, which a key-name check (no values printed) confirmed.
  - The window now uses runs created 2025-10-04 to 2025-10-09 whose latest attempt started before 2025-10-10, and checks that `curve_date` equals `date` and that the model is llama70b. A re-run keeps its run's commit, so runs created on 2025-10-03 are left out. This was chosen from run dates and counts only. Each configuration has 5 or 6 runs.
  - The seven calibration configurations are left out of every variant's summaries.
  - Added the memory_limited and trt_batch_wait flags (10 and 36 configurations) and their handling.
  - S1 changed to (concurrency - 1) × (TTFT - TPOT) / (output tokens - 1).
  - Throughput is predicted by replaying the client's closed loop. The simple identity ignores the last requests finishing after the average.
  - Declared headline statistics H1 to H3 and the sensitivity checks, removed the undeclared "both" set, and added V1h (0.086 ms per layer) as a sensitivity check.
  - `analyze.py` recomputes the blind predictions and refuses a predictions file that differs.
  - Rewrote the paper.tex line 999 reference and added the limits (runner clusters, the B200 cache change, re-tokenization).
- **Blind predictions regenerated** with the revised `predict.py`: 1,716 rows (429 configurations × V0, V1, V1h, V2). 21 tests pass.

## 2026-12-19, freeze

- **Frozen at 2026-12-19T14:57:06Z, before any comparison.** The only change at freeze was the `status` field of `plan.json`. The SHA-256 hashes of the plan, code, tests, blind predictions and snapshot manifest are in `FREEZE.sha256`. The snapshot files matched `manifest.json`.
- **Config-only checks before the freeze (no metric values printed).** Every one of the 429 configurations has 5 or 6 runs in the window. All in-window fp8 rows have spec_method none, no disaggregation, a single node and equal prefill and decode TP. The only in-window fp8 rows outside the plan are MI355X (120 rows per length pair), which the plan excludes.

## 2026-12-19, frozen run

- **Run s1.** `analyze.py` ran on the real snapshot at about 14:58 UTC, with every file in `FREEZE.sha256` unchanged (checked before and after). It wrote 2,574 result rows to out/s1-frozen. No code, plan or prediction was changed after the run.
- **Write-up.** `RESULTS.md` gives the headline and descriptive ratios. It has no measured values.

## 2026-12-19, data terms

- I asked SemiAnalysis about reusing the measured values (InferenceX discussion #5782, and an email). An InferenceX maintainer confirmed that the data is covered under Apache 2.0 and asked for credit. The measured medians can be included with credit to InferenceX. This changes the `data_use` note in the frozen `plan.json`, which is left as frozen. The analysis itself is unchanged.
