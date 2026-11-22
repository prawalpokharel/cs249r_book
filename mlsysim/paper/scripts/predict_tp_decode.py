#!/usr/bin/env python3
"""Write MLSys·im's predictions for every configuration of paper/data/gpu-tp-decode/plan.json.

The predictions are committed with the plan, before any run, so the comparison in
``analyze_tp_decode.py`` cannot be tuned to the measurements.

    python paper/scripts/predict_tp_decode.py            # write predictions.csv
    python paper/scripts/predict_tp_decode.py --check    # fail if the committed file differs

For each configuration (TP degree k, batch B, layers L, hidden size h):

* P0, the weight-read floor the paper's Benchmark 2b uses:
  ``DecodeBoundModel(tp_size=k).memory_time`` = weights / (k x memory bandwidth).
* P1, ``ServingModel``'s decode step with its compute and memory terms divided by k.
  ServingModel itself has no TP input; this is its decode-step helper at the plan's
  mean context length and efficiency, with each device holding 1/k of the weights,
  KV cache, and FLOPs. At k = 1 it equals ``ServingModel(...).itl``.
* P2 = P1 + 2L ring AllReduces of B x h fp16 values, priced by
  ``calc_ring_allreduce_time`` with the registry's one-way NVLink bandwidth and
  NVLink latency, with no overlap. No solver computes this for serving. It uses
  the ingredients ``DistributedModel`` uses for intra-node TP (ring AllReduce,
  ``TP_ALLREDUCES_PER_LAYER_FORWARD`` per layer, the accelerator's one-way NVLink
  rate, which equals the DGX nodes' ``intra_node_bw``, and its NVLink latency) and
  the structure of the book's ``TensorParallelSpeedupScenario``.
* For the eager arm, P1 and P2 add one ``KERNEL_LAUNCH_LATENCY_US`` per layer as
  the layer tax; ``engine/calibration.py`` leaves the eager tax to the caller, and
  this is the smallest per-layer value consistent with the package's launch latency.
* P0 adjusted: (weights - embedding table + KV cache at the mean context) / (k x
  memory bandwidth), a sensitivity check on P0 (decode reads only B rows of the
  embedding table, and P0 leaves out the KV cache).

Energy per output token uses the k boards: rated TDP x k x P2 / B, and the
proportional rule TDP x k x (idle + dynamic x u) x P2 / B, where u is the step's
FLOPs over (k x peak x P2), as ``Engine.solve`` computes it. ``work_ms_per_device``
is one device's share of the step's FLOPs at full peak, so the analysis can apply
the same rule at the measured step time.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "gpu-tp-decode"
COLUMNS = [
    "id", "device", "workload", "tp", "arm", "batch", "prompt_tokens", "output_tokens", "model_seq_len",
    "efficiency", "layers", "hidden", "vocab", "memory_bandwidth_gbs", "weight_bytes", "embedding_bytes",
    "kv_bytes", "layer_weight_bytes_per_device", "allreduce_bytes", "p0_floor_ms", "p0_adjusted_ms",
    "layer_tax_ms", "p1_serving_ms", "p1_bound",
    "allreduce_us", "allreduces_per_step", "collectives_ms", "p2_composed_ms", "tdp_w",
    "work_ms_per_device", "utilization_at_p2", "rated_p2_j_per_token", "proportional_p2_j_per_token",
]


def resolve(path: str):
    import mlsysim

    obj = mlsysim
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def model_seq_len(rule: str, prompt_tokens: int, output_tokens: int) -> int:
    if rule != "mean_context":
        raise ValueError(f"unknown model_seq_len rule {rule!r}")
    return prompt_tokens + output_tokens // 2


def predict(plan: dict, config: dict) -> dict:
    from mlsysim import Q_
    from mlsysim.core.units import resolve_precision
    from mlsysim.engine import calibration
    from mlsysim.engine.solvers._decode import decode_step
    from mlsysim.engine.solvers.distributed import TP_ALLREDUCES_PER_LAYER_FORWARD
    from mlsysim.physics.communication import calc_ring_allreduce_time
    from mlsysim.solvers import DecodeBoundModel

    workload = plan["workloads"][config["workload"]]
    model = resolve(workload["registry"])
    hardware = resolve(plan["devices"][config["device"]]["registry"])
    k, batch = config["tp"], config["batch"]
    efficiency = workload["efficiency"]
    precision, bpe = resolve_precision(workload["precision"])
    seq_len = model_seq_len(workload["model_seq_len"], config["prompt_tokens"], config["output_tokens"])

    p0 = DecodeBoundModel().solve(model, hardware, precision, batch, tp_size=k).memory_time.m_as("ms")
    kv = model.get_kv_cache_size(seq_len=seq_len, batch_size=batch, precision=bpe)
    step = decode_step(model, hardware, batch_size=batch, context_tokens=seq_len, precision=precision,
                       bytes_per_element=bpe, kv_bytes=kv, efficiency=efficiency)
    compute, memory = step.compute.m_as("ms") / k, step.memory.m_as("ms") / k
    tax = model.layers * calibration.KERNEL_LAUNCH_LATENCY_US / 1000.0 if config["arm"] == "eager" else 0.0
    p1 = max(compute, memory) + step.overhead.m_as("ms") + tax
    weights = model.size_in_bytes(bpe).m_as("B")
    embedding = workload["vocab_size"] * model.hidden_dim * bpe.m_as("B")
    lm_head = 0.0 if workload["tied_embeddings"] else embedding
    bandwidth = hardware.memory.bandwidth.m_as("B/s")
    p0_adjusted = (weights - embedding + kv.m_as("B")) / (k * bandwidth) * 1000.0
    message = Q_(batch * model.hidden_dim * bpe.m_as("B"), "B")
    per_op = calc_ring_allreduce_time(message, k, hardware.nvlink.bandwidth_per_direction,
                                      hardware.nvlink.latency).m_as("us")
    count = TP_ALLREDUCES_PER_LAYER_FORWARD * model.layers if k > 1 else 0
    collectives = count * per_op / 1000.0
    p2 = p1 + collectives
    tdp = hardware.tdp.m_as("W")
    # step.compute = FLOPs / (peak x efficiency); one device does 1/k of them.
    work_ms = step.compute.m_as("ms") * efficiency / k
    u = max(0.0, min(work_ms / p2, 1.0))
    power = tdp * (calibration.ENERGY_IDLE_FRACTION + calibration.ENERGY_DYNAMIC_FRACTION * u)
    return {
        **{key: config[key] for key in ("id", "device", "workload", "tp", "arm", "batch", "prompt_tokens",
                                        "output_tokens")},
        "model_seq_len": seq_len, "efficiency": efficiency, "layers": model.layers,
        "hidden": model.hidden_dim, "vocab": workload["vocab_size"], "memory_bandwidth_gbs": bandwidth / 1e9,
        "weight_bytes": weights, "embedding_bytes": embedding, "kv_bytes": kv.m_as("B"),
        "layer_weight_bytes_per_device": (weights - embedding - lm_head) / k,
        "allreduce_bytes": int(message.m_as("B")),
        "p0_floor_ms": p0, "p0_adjusted_ms": p0_adjusted, "layer_tax_ms": tax, "p1_serving_ms": p1, "p1_bound": "compute" if compute > memory else "memory",
        "allreduce_us": per_op, "allreduces_per_step": count, "collectives_ms": collectives,
        "p2_composed_ms": p2, "tdp_w": tdp, "work_ms_per_device": work_ms, "utilization_at_p2": u,
        "rated_p2_j_per_token": tdp * k * p2 / 1000.0 / batch,
        "proportional_p2_j_per_token": power * k * p2 / 1000.0 / batch,
    }


def fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render(plan: dict) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, COLUMNS, lineterminator="\n")
    writer.writeheader()
    for config in plan["configs"]:
        writer.writerow({key: fmt(value) for key, value in predict(plan, config).items()})
    return out.getvalue()


def provenance(plan_path: Path) -> dict:
    import mlsysim
    from mlsysim.engine import calibration

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=DATA, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "mlsysim_version": getattr(mlsysim, "__version__", None),
        "git_parent_commit": git("rev-parse", "HEAD"),
        # The analysis applies the same rule at the measured step time.
        "proportional_rule": {"idle_fraction": calibration.ENERGY_IDLE_FRACTION,
                              "dynamic_fraction": calibration.ENERGY_DYNAMIC_FRACTION},
        "note": ("Written before any run. git_parent_commit is the commit the package was read from; the "
                 "plan and this script are new in the commit that adds this file."),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--check", action="store_true", help="fail if predictions.csv is stale")
    args = parser.parse_args(argv)
    plan_path = args.data / "plan.json"
    plan = json.loads(plan_path.read_text())
    text = render(plan)
    target = args.data / "predictions.csv"
    if args.check:
        if not target.exists() or target.read_text() != text:
            print(f"{target} does not match the plan and the current package", file=sys.stderr)
            return 1
        return 0
    target.write_text(text)
    (args.data / "predictions.provenance.json").write_text(json.dumps(provenance(plan_path), indent=2) + "\n")
    print(f"wrote {target} ({len(plan['configs'])} configurations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
