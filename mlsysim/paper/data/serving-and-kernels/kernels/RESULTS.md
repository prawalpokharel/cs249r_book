# Results of part C

28 counted sessions on 28 different GPUs, measured from 2026-12-20 to 2026-12-22 with one software stack (PyTorch 2.13.0, CUDA 12.9, cuBLAS 12.9.1.4). The plan, the registry predictions and the analysis code were frozen before the first main session. `HISTORY.md` logs every later change. The tables show the median over a device's cards. Leaving out the points flagged for a thermal or hardware slowdown changes no value shown.

## 1. Sustained bandwidth (GB/s)

| Device | Cards | Registry | Read at 16 GiB [min, max] | Read over registry | Triad | BabelStream Dot | uBenchX |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H100 | 5 | 3,350 | 3,124 [3,123, 3,131] | 0.933 | 3,059 | 3,178 | 3,053 |
| H200 | 5 | 4,800 | 4,260 [4,221, 4,265] | 0.887 | 4,083 | 4,451 | 4,305 |
| B200 | 5 | 8,000 | 6,210 [6,046, 6,233] | 0.776 | 5,748 | 6,672 | 6,605 |
| A100 | 7 | 2,039 | 1,770 [1,768, 1,775] | 0.868 | 1,674 | 1,748 | none |
| B300 | 3 | 8,000 | 6,160 [6,154, 6,161] | 0.770 | 5,927 | 6,499 | none |
| L4 | 3 | 300 | 262 [262, 262] | 0.872 | 237 | 260 | none |

- The read rate is the device's sustained bandwidth in everything below.
- BabelStream reports its fastest iteration, so its rate is expected to be a little higher.
- The copy rates in `bandwidth.csv` are too low for a direct copy on H200 and B200. A copy inside a CUDA graph runs 1.6 and 2.2 times slower there than the same copy launched directly. This was found after the runs, and no other result uses the copy.

## 2. Efficiency of large square GEMMs

η is the measured rate over the rate `peak_for_precision` returns. In brackets are the measured rates where the registry has no entry for the precision and the function falls back to `peak_flops`.

| Device | fp32 | tf32 | fp16 | bf16 | fp8 |
| --- | --- | --- | --- | --- | --- |
| H100 | 0.741 | 0.705 | 0.664 | 0.687 | 0.647 |
| H200 | 0.753 | 0.678 | (647 TFLOP/s) | (666 TFLOP/s) | 0.641 |
| B200 | 0.883 | 0.640 | 0.596 | 0.625 | 0.606 |
| A100 | 0.974 | 0.836 | 0.858 | 0.880 | none |
| B300 | (66 TFLOP/s) | (722 TFLOP/s) | 0.580 | 0.619 | 0.603 |
| L4 | 0.302 | (25 TFLOP/s) | (54 TFLOP/s) | (56 TFLOP/s) | (104 TFLOP/s) |

- MLSys·im's default η is 0.5. Every η measured here is above it except the L4's, which runs at its 72 W power cap.
- The fallback matters most on the B300. It returns 2,250 TFLOP/s for fp32 and tf32, and the datasheet rates are 75 and 1,125. The L4 falls back to 121 TFLOP/s, which is right for fp16 and bf16, twice the datasheet rate for tf32 and half of it for fp8. On the H200 the fallback of 989 is the right rate.

## 3. Memory-bound or compute-bound

- On points more than one octave from the measured knee, the registry label is right on 2,037 of 2,040, and the C1 label on all 2,040. The three misses are the output matrix of Llama-3-8B in fp8, at M = 128 on H200 and M = 192 on B200 and B300.
- The plan leaves out the 544 points within one octave of the knee. On those the registry label is right on 369 (68%, and 32 of 64 on the A100) and the C1 label on 512 (94%).
- Predicted knee over measured knee, median over the matrices:

| Device | Registry | C1 |
| --- | --- | --- |
| H100 | 0.66 | 0.97 |
| H200 | 0.62 | 0.93 |
| B200 | 0.63 | 1.01 |
| A100 | 0.50 | 1.01 |
| B300 | 0.65 | 1.03 |
| L4 | 0.98 | 1.05 |

## 4. Time on kernels that were not used to measure the inputs

Each cell is the geometric mean of predicted over measured time, then the median absolute error. C1 uses the read bandwidth of table 1 and the measured rates of table 2.

| Kernels | Points | Registry | C1 |
| --- | --- | --- | --- |
| GEMM, M up to 16 | 680 | 0.71, 25% | 0.84, 12% |
| GEMM, M 32 to 768 | 1,360 | 0.82, 25% | 0.78, 19% |
| GEMM, M from 1024 | 544 | 1.24, 26% | 0.96, 3.0% |
| Prefill attention | 144 | 0.44, 50% | 0.35, 67% |
| Decode attention | 646 | 0.50, 43% | 0.59, 32% |

The median absolute error by device, registry / C1:

| Device | GEMM, M up to 16 | GEMM, M 32 to 768 | GEMM, M from 1024 | Prefill attention | Decode attention |
| --- | --- | --- | --- | --- | --- |
| H100 | 13% / 7.0% | 19% / 11% | 33% / 1.8% | 47% / 60% | 31% / 25% |
| H200 | 25% / 16% | 22% / 16% | 31% / 1.6% | 46% / 60% | 51% / 45% |
| B200 | 33% / 14% | 29% / 25% | 15% / 5.3% | 74% / 79% | 64% / 54% |
| A100 | 25% / 13% | 29% / 21% | 64% / 4.8% | 24% / 42% | 32% / 21% |
| B300 | 34% / 14% | 30% / 26% | 14% / 4.6% | 74% / 78% | 63% / 52% |
| L4 | 17% / 4.6% | 25% / 17% | 15% / 5.7% | 17% / 8.4% | 16% / 3.6% |

- C1 is accurate on large GEMMs on every device.
- C1 does not describe attention on the five faster devices. The kernels take longer than the two numbers allow. For prefill the higher η shortens the prediction, so the error grows. On the L4, attention is close to the roofline.

## A100 by power limit

| Limit | Cards | Read GB/s | η fp32 | η tf32 | η fp16 | η bf16 |
| --- | --- | --- | --- | --- | --- | --- |
| 400 W | 3 | 1,775 | 0.971 | 0.771 | 0.795 | 0.815 |
| 500 W | 4 | 1,770 | 0.975 | 0.851 | 0.879 | 0.899 |

- The registry's TDP is 400 W. In tf32, fp16 and bf16 the best 400 W card is below the worst 500 W card.
- On the 16384 square GEMMs the 400 W cards take 9 to 13% longer in these precisions. Their lower clock accounts for that to within about 1%.
- The label test gives 240 of 240 in both groups.
- Two of the three 400 W cards were added after the first A100 results were seen.

## 5. Part A's serving rows with these inputs (V4)

A's pooled rows on one H200 or B200, with the same statistics as table 4. H100 has no row at TP 1. V2 uses uBenchX bandwidth, and V3 adds an η fitted on serving data. V4 uses the read bandwidth and fp8 η measured here. All three use 0.052 ms per layer from `gpu-tp-decode`.

| Metric | Rows | V2 | V3 | V4 |
| --- | --- | --- | --- | --- |
| TTFT | 42 | 0.67, 30% | 0.72, 26% | 0.54, 43% |
| TPOT | 54 | 0.79, 11% | 0.79, 11% | 0.81, 8.5% |
| Throughput per GPU | 54 | 1.26, 13% | 1.26, 13% | 1.22, 8.9% |

- TPOT and throughput improve a little over V2, and not at concurrency 4 (3.6% against 3.4% for TPOT). The bandwidth measured here is below uBenchX (6% on B200, 1% on H200). That slows predictions that were too fast, so it may partly make up for the prefills V4 leaves out.
- The TPOT error is 6.6% up to concurrency 16 and 28% from 32 up. As shipped (V0) it is 43% over all 54 rows.
- TTFT gets worse than V0 (30%). The η measured here is 0.61 to 0.64. The η that fits TTFT is 0.37 to 0.57, and it also absorbs time outside the kernels.
- A's results, with V3's fitted η, were known when V4 was designed. Its rules were frozen before the kernels were measured.

## Limits

- 3 to 7 cards per device. H200, B200 and L4 come from RunPod only, and B300 from Runware only.
- η belongs to the device together with this cuBLAS version and power limit.
- Attention is PyTorch SDPA. Serving engines use other kernels. On H100, H200 and B200 the first point of each attention unit (8B bf16 prefill at 512 tokens, and 8B bf16 decode at batch 1 and 1,024 tokens of context) ran on cuDNN in every pass, and the other 130 points ran on Flash. The B300 has no kernel names.
- All 500 W A100s came from Runware and all 400 W ones from RunPod, so only the clock comparison ties the gap to the power limit.
- The profiler recorded no kernels on the B300 and missed some on other devices. Points with no profiler time use the graph probe to pick the timing method. The medians come from CUDA events and graph replays.
