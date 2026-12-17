# Tensor-parallel decode: measured latency, collectives, and board energy

This test measures decode inter-token latency (ITL) and GPU-board energy of
single-node tensor-parallel (TP) serving at several TP degrees. It also measures
the AllReduce on its own, and compares both with MLSys·im predictions written
before any run.

It tests the account in the paper's Benchmark 2b that "a fixed per-step cost, such
as tensor-parallel collectives and runtime overhead, fits this pattern better than
a constant fraction of peak bandwidth." That account rests on published NIM
measurements from different releases and precisions, which cannot separate the two.

**In short** (added on 2026-12-16, after all runs):

- A fixed cost per step fits 24 of the 27 combinations of GPU type, model and batch
  size. In the main one (Llama-3.1-70B on 8 H100 GPUs, batch 1) it is 5.5 ms of an
  11.5 ms step.
- Collectives are a median 25% of the extra time that TP adds, so they do not explain
  most of it. This test cannot say how much of the rest is host time.
- MLSys·im's fullest prediction (P2) is too low, by a median factor of 1.62 on one GPU
  and 3.25 on eight.
- The book's `Llama3_70B_ReplicaDecodeBudget` scenario assumes an 85 ms step for a 70B
  model on 8 H100 GPUs. Measured, it is 11.5 ms with compiled graphs and 25.6 ms without.

`../gpu-tp-followup/` is a second test, finished on 2026-12-17. It measures how much of the fixed
cost is the GPU waiting for the host. That is 37 to 44% for Llama-3.1-8B at batch 1, and about 20%
for the main combination.

`RESULTS.md` answers the six questions below in detail. `RULES.md` has the design, the analysis rules
and the exclusions. The plan, the predictions and the first analysis were committed before any run.
`HISTORY.md` has every later change, the list of runs and the checks. Changes 3 to 7 there were
committed only after the last run, so the repository does not prove their dates.

## Questions

1. **Fixed cost or constant fraction.** As TP grows, does ITL minus the floor stay
   about constant in milliseconds, or shrink with the floor?
2. **Mechanism.** How much of the TP overhead do collectives account for?
3. **Model error.** How far are P0, P1, and P2 from the measured step, and does the
   error grow with TP?
4. **Energy.** How does board energy per output token change with TP, and do TDP x k
   x P2 and the proportional rule track that change?
5. **Book scenario.** The measured 70B step at TP = 8 and batch 1 on H100, with CUDA
   graphs and in eager mode, and its kernel shares, next to
   `Llama3_70B_ReplicaDecodeBudget`. That scenario models Llama-2-70B, which has a
   32,000-token vocabulary. The intervals map as GEMM to GEMM, attention to
   attention, AllReduce to collective, element-wise to other, and launch to the time
   outside kernels.
6. **Collective implementation.** With vLLM's custom AllReduce switched off, does ITL
   change by what the measured per-collective difference predicts?

The primary cell is 70B, H100, batch 1, the configuration of Benchmark 2b. The other
cells are reported the same way and are descriptive. The answers are reported
whichever way they go.

## Limits

- One engine, vLLM 0.6.4.post1. Other runtimes may have smaller per-step costs.
- One node with NVLink and NVSwitch. No multi-node TP.
- fp16, 128-token prompts, 512 output tokens.
- GPU boards only.
- vLLM's TP workers synchronize through shared memory and the host, so host time
  depends on the platform. RunPod pods and Vast.ai instances are Docker containers.
  Modal runs containers in gVisor, which adds cost to system calls. The CPU check
  shows how hosts differ, but this test cannot remove a platform's share of host time.
- RunPod and Modal do not expose the host machine. The runs of a configuration there
  are known to be different containers, and nothing more is known about their
  machines. The H100 runs on Vast.ai name two machines of one provider (change 6).

## How to check this folder

From `mlsysim/`, with the repository's Python environment:

```bash
python paper/scripts/predict_tp_decode.py --check
python paper/scripts/analyze_tp_decode.py --check
python -m pytest tests/test_tp_decode.py tests/test_tp_decode_runpod.py tests/test_tp_decode_vast.py
```

The second command needs each run's `trials.jsonl`, which is not in this repository (see
Files). Without them it says so and changes nothing. The manifests here have each
file's SHA-256.

## Files

- `plan.json`, `pilot-plan.json`: the declared plans.
- `predictions.csv`, `predictions.provenance.json`: MLSys·im's predictions, written
  before any run by `../../scripts/predict_tp_decode.py`.
- `runs/<run>/manifest.json`: one per container. It records:
  - the GPUs, topology and environment;
  - the board and CPU checks;
  - the collectives benchmark with its NCCL transport lines;
  - every engine's settings and profile summary;
  - the SHA-256 of the run's `trials.jsonl`.

  The trials files (21 MB) and the raw profiler traces (18 GB) are not in this
  repository. Two runs have no raw traces (`HISTORY.md`, "Raw traces").
- `runs/<run>.pod.json`: one per RunPod pod, written by the launcher.
- `runs/<run>.vast.json`: one per Vast.ai instance, written by `vast_tp_decode.py`.
- `runpod-requirements.txt`: the Python packages of every RunPod pod and Vast.ai
  instance.
- Summaries from `../../scripts/analyze_tp_decode.py`: `summary.csv`,
  `tp_scaling.csv`, `overhead.csv`, `collectives.csv`, `energy_choice.csv`,
  `profile.csv` and `consistency.csv`.
  - In `tp_scaling.csv`, the `*_by_run` columns give each run's fit and bootstrap
    interval, which the verdicts use. The `mean_of_runs_*` columns refit the mean over
    runs without a bootstrap. They have no interval, so their verdict can never be
    fixed per-step cost or closer to fixed, and no result uses them.
  - In `overhead.csv`, a row with `tp` equal to `k0` has Q6 columns only.

Scripts:
- `measure_tp_decode.py` (runner);
- `tp_collectives.py` and `tp_profile.py`;
- `runpod_tp_decode.py` (launcher), `vast_tp_decode.py` (the H100 launcher) and
  `modal_tp_decode.py` (the launcher of the November Modal pilots and of the 20 Modal
  containers);
- `predict_tp_decode.py` and `analyze_tp_decode.py`.

`measure_gpu_energy.py` and `gpu_energy_protocol.py` are imported and left unchanged.
