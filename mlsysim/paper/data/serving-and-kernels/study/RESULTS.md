# Results, frozen run s1

Run on 2026-12-19 with the plan, code and blind predictions frozen in `FREEZE.sha256`. Nothing was changed after the freeze. All numbers are predicted / measured ratios. The measured values are kept out of this file until SemiAnalysis is asked about data terms.

Ratios below 1 for TTFT and TPOT mean the measurement is slower than the prediction. For throughput, ratios above 1 mean the measurement is lower.

## Headline (TP 1, pooled rows)

TPOT and throughput use 82 rows. TTFT uses 70.

| | TTFT | TPOT | Throughput per GPU |
| --- | --- | --- | --- |
| H1: V0, MLSys·im as shipped, geometric mean | 0.61 | 0.48 | 2.07 |
| H1: V0, median absolute error | 32% | 50% | 96% |
| H3: V3, fitted efficiency, held-out rows, geometric mean | 0.73 | 0.74 | 1.33 |
| H3: V3, median absolute error | 26% | 17% | 19% |

**H2.** Each declared addition moved every one of the 82 TPOT and throughput rows closer to the measurement:
- Adding 0.052 ms per layer (V0 to V1) cut the median |log ratio| by 0.25.
- Using uBenchX bandwidth (V1 to V2) cut it by a further 0.14.
- Both additions raise the predicted TPOT, and V0 was below the measured TPOT on every row. So H2 shows that neither addition overshoots on any row.

**Sensitivity checks:**
- Without MI325X, H1 and H3 change by 0.07 or less.
- With 0.086 ms per layer (V1h), the change from V0 is larger, at 0.38. This fits the gpu-tp-decode note that 0.052 ms is too low at large batches.

## Where the gap comes from (descriptive)

**TPOT grows with concurrency.** V2 and V3 give the same TPOT, because every decode step is memory-bound and the fitted efficiency only changes the compute term.

| Concurrency | 4 | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- |
| V0 TPOT ratio | 0.59 | 0.53 | 0.47 | 0.44 | 0.38 |
| V2 TPOT ratio | 0.95 | 0.85 | 0.74 | 0.67 | 0.60 |
| S1 TPOT ratio | 0.96 | 0.96 | 0.91 | 0.93 | 0.91 |

At concurrency 4, V2 is within 5% of the measured TPOT on average. The gap that opens at higher concurrency is close to the declared S1 term, the prefills of other requests mixed into decode steps:
- With S1, 68% of TPOT rows are within 10% and 95% within 25%.
- S1 is outside MLSys·im and is reported beside V3.

**TTFT.**
- V3's fitted efficiency is 0.37 to 0.57 on NVIDIA, 0.55 on MI325X and 0.24 on MI300X. No fit reached a bound.
- The held-out TTFT ratio is 0.66 to 0.81 by device and engine. Prompt length changes it little (0.69 to 0.76).

**More GPUs per model (secondary set, TP 2 to 8).** The ideal split falls further below the measurement as TP grows. TTFT falls most because the split leaves out collectives and fixed per-pass time.

| TP | 2 | 4 | 8 |
| --- | --- | --- | --- |
| V3 TPOT ratio | 0.68 | 0.65 | 0.60 |
| V3 TTFT ratio | 0.56 | 0.41 | 0.25 |

**Flagged groups** (left out of pooled statistics, as declared):
- **memory_limited** (10 configurations): TTFT ratio about 0.01. The requests queue because the batch does not fit in memory.
- **trt_batch_wait** (36 configurations): TTFT ratio 0.10 to 0.14. The engine's 20-iteration prefill wait sets the TTFT.

**Rows that measure faster than the prediction:**
- **V0:** 9 of 376 pooled TTFT rows, at up to 33%. Three are H200 TensorRT-LLM on 8k/1k and six are MI325X, whose registry fp8 rate is its FP16 peak. None of the 412 TPOT rows.
- **V2 and V3:** 18 TPOT rows at up to 5%, all TensorRT-LLM with 1k inputs at concurrency 4 to 16.
- **V3:** 5 TTFT rows at up to 20%, all AMD.

**Run-to-run spread.**
- The median spread across the 5 or 6 runs is 4% for TTFT, 1.2% for TPOT and 1.1% for throughput.
- 25 configurations have a spread above 50% on some metric. The largest are on H200 at TP 2. The medians limit their effect, but the share of rows within the run-to-run spread is low for every variant (5% to 26%).

## Reading

MLSys·im's terms as shipped sit about 2 times below the measured serving latency on one GPU, and below it on almost every row. Two measured inputs declared in advance, a time per layer and sustained bandwidth, bring TPOT to within 5% at concurrency 4. The rest of the TPOT gap tracks concurrency and matches prefill interference, which is outside the model. This adds public, cross-vendor evidence for the paper's reading of the gap as what the terms leave out.

## Exposure note

V0's TPOT level was not blind. A reviewer had seen rough ratios on rows outside the window (0.52 to 0.69 at concurrency 4 and 0.32 to 0.47 at 64), and the frozen run agrees with them. All other numbers were first seen in this run.
