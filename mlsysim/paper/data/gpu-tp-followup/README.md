# Tensor-parallel decode follow-up: where the fixed cost comes from

MLSys·im predicts a decode step from the time to read the model's weights. With tensor
parallelism (TP), which splits a model over several GPUs, the measured step is much longer than
that. The first test, in `../gpu-tp-decode/`, found that most of the difference is a fixed cost,
a part of each step that does not shrink as GPUs are added. This follow-up measures what that
cost is made of, repeats the first test's main result and tries a newer engine.

## Answers

1. **Is the fixed cost time that the GPU waits for the host (the CPU and the serving software)?**
   Partly. On vLLM 0.6.4.post1 with one request on 2 to 8 GPUs, it waits 1.0 to 1.5 ms per step.
   That is 37 to 44% of the fixed cost for Llama-3.1-8B and 20% for Llama-3.1-70B. The rest is GPU
   time. With 64 requests at once, the wait is about half of the fixed cost for 8B.
2. **Does the first test's main result come out again?** Yes. Llama-3.1-70B on 8 H100 GPUs with
   one request takes 11.54 ms per step, against 11.50 ms, on the same machine. On H100 machines
   with another CPU it takes 11.62 and 11.73 ms.
3. **Does a newer engine remove the fixed cost?** It removes the wait and leaves the GPU part. On
   vLLM 0.35.0 the GPU waits 0.03 to 0.04 ms per step, and every step is 7 to 44% shorter. The
   GPU part changes little.

Fixed cost per step with one request, in ms, with one value per run:

| Model | Machine | vLLM | Fixed cost | Host part | GPU part | GPU part per layer |
| --- | --- | --- | --- | --- | --- | --- |
| 8B | H100-A | 0.6.4.post1 | 2.76, 2.77 | 1.03, 1.05 | 1.73, 1.72 | 54, 54 µs |
| 8B | H200 | 0.6.4.post1 | 2.90, 2.95 | 1.07, 1.11 | 1.83, 1.84 | 57, 57 µs |
| 8B | A100 | 0.6.4.post1 | 3.48, 3.45 | 1.52, 1.49 | 1.96, 1.97 | 61, 61 µs |
| 70B | H100-A | 0.6.4.post1 | 5.58, 5.54 | 1.09, 1.10 | 4.49, 4.44 | 56, 56 µs |
| 8B | H100-A | 0.35.0 | 1.65, 1.66 | 0.04, 0.04 | 1.61, 1.62 | 50, 51 µs |
| 70B | H100-A | 0.35.0 | 4.35, 4.21 | 0.03, 0.04 | 4.31, 4.17 | 54, 52 µs |

## What this means for MLSys·im

**MLSys·im already has a setting for this cost, and its default is zero.** `ServingModel` takes
`layer_overhead_ms`, an extra time per layer. The comment in `engine/calibration.py` says it is zero
because compiled graphs launch the whole step at once. These runs used compiled graphs. On the newer
engine the host's part is nearly gone, and 50 to 54 µs of GPU time per layer are still there.

To see how far one number goes, I took the fixed cost per layer from 8B on H100-A and added it to
the `ServingModel` step split ideally over the GPUs. I compared the sum with other steps at batch 1
on 2 to 8 GPUs. I did this after reading the results (`layer_cost.csv`):

| vLLM | Time per layer | Tested on | Median error (largest) | Median error today, P2 (largest) |
| --- | --- | --- | --- | --- |
| 0.6.4.post1 | 86 µs | 13B and 70B on three GPU types, 18 steps of the first test | 5.6% (16%) | 47% (72%) |
| 0.35.0 | 52 µs | 70B on H100-A, 10 steps of this test | 7.3% (9.2%) | 30% (37%) |

P2 is MLSys·im's fullest prediction, with the AllReduces. At batch 16 and 64 the same numbers are
too low, by a median of 17 and 31% for 13B and 70B.

- **The default.** Zero is right for a lower bound. The comment should say that compiled graphs
  remove the host's launches and leave GPU time that does not shrink with TP.
- **The paper.** Benchmark 2b names "tensor-parallel collectives and runtime overhead" as a
  likely fixed cost. On 0.35.0, AllReduce is 20 to 22% of it. The rest is GPU time in matrix
  multiplies, attention and other kernels that does not shrink as GPUs are added.

## What was known before

- [LIMINAL](https://arxiv.org/abs/2507.14397) (Davies et al., 2025) adds a fitted time per layer to
  the larger of compute and memory time, as I do above. On 8 H100s with vLLM it finds 95 to 138 µs.
- vLLM's developers reported in 2024 that the GPU worked 38% of the time for Llama 3 8B on one
  H100, and that the rest went to scheduling and the HTTP server
  ([vLLM 0.6.0](https://vllm.ai/blog/2024-09-05-perf-update)).
- Scheduling the next step while the GPU works became vLLM's default in
  [0.14.0](https://github.com/vllm-project/vllm/releases/tag/v0.14.0).
  [SGLang 0.4](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4) had done the same in 2024.
- [TaxBreak](https://arxiv.org/abs/2603.12465) splits the host's overhead into its parts, and
  [Chung et al.](https://arxiv.org/abs/2603.22774) show that too few CPU cores slow down
  multi-GPU serving even with compiled graphs.

So a time per layer and a large host part on the old engine were both known. I did not find a
measurement that splits the part of the step that does not shrink with TP into host and GPU time, or
one that follows both parts across two engine versions on one machine.

## Method

- **Machines.** A100, H200, H100-A (the machine of the first test's main result) and H100-B
  (H100 with another CPU model), each with 8 GPUs and two runs.
- **Host and GPU time.** Events on the GPU give each step's length T and the time in which the
  GPU runs the model. The GPU's work between two model runs comes from a profile. Together they
  are G, and the host time is H = T - G.
- **Fixed cost.** The fit T(k) = a + b x P0(k) over k = 2, 4 and 8 GPUs, where P0 is the time to
  read the weights at full memory bandwidth. The fixed cost is a. The same fit on H and on G
  splits it into the host part and the GPU part.
- **Check with known delays.** Every run adds 1 ms on the CPU, which has to appear in H, and 1 ms
  on the GPU, which has to appear in G.
- **Rules.** The questions, predictions and analysis were committed before the main runs. Until the
  last run was in, I had read only which checks passed and how much of each delay came back. Three
  checks had changed after the pilots (changes 5 to 7 in `HISTORY.md`). Under the rules as first
  written, none of the runs would have counted for question 1. `RESULTS.md` shows which check each
  run would have failed.

## Limits

- One machine for each of A100, H200 and H100-A. The host part depends on the CPU: the H100
  machines with the other CPU gave 43 and 46% for 8B, against 37 and 38%.
- H100-B failed its delay check in all four tries, so it gives no answer of its own.
  `RESULTS.md` looks at why.
- The engine runs offline with a fixed batch. A server with arriving requests has more host work.
- Llama models in fp16, one node, two vLLM versions. 0.35.0 also has newer PyTorch, CUDA and NCCL
  versions, so the difference between the two is not only vLLM's.
- I chose the test of one time per layer, and everything else marked "after the results" in
  `RESULTS.md`, after reading the data.

## How to check this folder

From `mlsysim/`, with the repository's Python environment:

```bash
python paper/scripts/tp_followup/build_plan.py --check
python paper/scripts/predict_tp_decode.py --data paper/data/gpu-tp-followup --check
python paper/scripts/tp_followup/analyze.py --check
python paper/scripts/tp_followup/layer_cost.py --check
python -m pytest tests/test_tp_followup_*.py
```

## Files

| File | What it has |
| --- | --- |
| `RESULTS.md` | Every result in detail |
| `RULES.md`, `HISTORY.md` | The rules, and every change to them with its date and reason |
| `plan.json`, `predictions.csv` | The plan, and MLSys·im's predictions from before the runs |
| `runs/` | One folder per run, with its settings, checks and measurements |
| `steps.csv`, `host_share.csv`, `versions.csv` and the other `.csv` files | The analysis output, described in `RULES.md` |
| `../../scripts/tp_followup/` | The runner, the GPU probe and the analysis |
