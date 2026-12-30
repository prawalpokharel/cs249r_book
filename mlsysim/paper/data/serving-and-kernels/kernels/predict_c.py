#!/usr/bin/env python3
"""MLSys·im's prediction for every point of part C, from the registry alone.

Usage: python3 predict_c.py OUT_DIR

It reads plan.json and the MLSys·im source in ../src/mlsysim. It reads no
measurement, so its output cannot be tuned to them. It writes:
- predictions_registry.csv: one row per (device, point)
- knees_registry.csv: the predicted knee M of each model-shaped GEMM

For each point, time is max(compute, memory) from calc_bottleneck, the function
Engine.solve uses, with:
- compute rate = efficiency x peak_for_precision(precision), at efficiency 0.5
- memory rate = the registry memory bandwidth
- work and traffic from grid.py's counting rules, and no dispatch time.

A rate that peak_for_precision takes from peak_flops because the registry has no
entry for that precision (or its fp16 aliases) is marked fallback.
"""

from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import grid  # noqa: E402

FIELDS = ["device", "point_id", "unit", "kind", "precision", "flops", "bytes", "rate_key", "fallback",
          "peak_tflops", "efficiency", "bandwidth_gbs", "compute_s", "memory_s", "time_s", "bound"]
KNEE_FIELDS = ["device", "model", "matrix", "precision", "rate_key", "fallback", "peak_tflops", "efficiency",
               "bandwidth_gbs", "knee_m"]


def mlsysim_path(plan: dict) -> Path:
    return (HERE / plan["mlsysim"]["source"]).resolve()


def import_mlsysim(plan: dict):
    path = str(mlsysim_path(plan))
    if path not in sys.path:
        sys.path.insert(0, path)
    from mlsysim.core.units import Q_
    from mlsysim.physics.performance import calc_bottleneck

    import mlsysim

    if mlsysim.__version__ != plan["mlsysim"]["version"]:
        raise SystemExit(f"MLSys·im {mlsysim.__version__} found, plan.json declares {plan['mlsysim']['version']}")
    return mlsysim, Q_, calc_bottleneck


def rate_source(hw, precision: str) -> tuple[str, bool]:
    """Which precision_flops key peak_for_precision uses, and whether it fell back to peak_flops.

    Mirrors hardware/types.py: fp16 and bf16 try themselves, then fp16_dense, fp16, bf16.
    Every other precision tries only itself.
    """
    key = {"float16": "fp16", "bfloat16": "bf16"}.get(precision.lower(), precision.lower())
    rates = {name.lower() for name in hw.compute.precision_flops}
    candidates = (key, "fp16_dense", "fp16", "bf16") if key in ("fp16", "bf16") else (key,)
    for name in candidates:
        if name in rates:
            return name, False
    return "peak_flops", True


class Registry:
    """Registry rates and the roofline time of one point."""

    def __init__(self, plan: dict):
        self.plan = plan
        self.mlsysim, self.Q_, self.calc_bottleneck = import_mlsysim(plan)
        self.hw = {key: getattr(self.mlsysim.Hardware.Cloud, dev["registry"]) for key, dev in plan["devices"].items()}
        self.precision_map = plan["prediction"]["precision_map"]

    def peak_flops(self, device: str, precision: str) -> float:
        """FLOP/s the registry uses for this precision on this device."""
        hw = self.hw[device]
        return hw.peak_for_precision(self.precision_map[precision]).m_as("flop/s")

    def rate_key(self, device: str, precision: str) -> tuple[str, bool]:
        return rate_source(self.hw[device], self.precision_map[precision])

    def bandwidth(self, device: str) -> float:
        return self.hw[device].memory.bandwidth.m_as("B/s")

    def time(self, flops: float, nbytes: float, compute_rate: float, bandwidth: float) -> dict:
        """Roofline time in seconds through MLSys·im's calc_bottleneck."""
        Q_ = self.Q_
        r = self.calc_bottleneck(Q_(flops, "flop"), Q_(nbytes, "byte"), Q_(compute_rate, "flop/s"),
                                 Q_(bandwidth, "B/s"))
        compute_s, memory_s = r["compute_ms"] / 1e3, r["memory_ms"] / 1e3
        return {"compute_s": compute_s, "memory_s": memory_s, "time_s": max(compute_s, memory_s),
                "bound": r["bottleneck"].lower()}


def knee_m(n: int, k: int, in_bytes: float, w_bytes: float, out_bytes: float, compute_rate: float,
           bandwidth: float) -> float:
    """M where 2MNK/F equals (M K a + K N w + M N o)/B for a GEMM. inf if the GEMM never turns compute-bound."""
    per_m = 2.0 * n * k / compute_rate - (k * in_bytes + n * out_bytes) / bandwidth
    if per_m <= 0:
        return math.inf
    return (k * n * w_bytes / bandwidth) / per_m


def gemm_byte_sizes(plan: dict, precision: str) -> tuple[int, int, int]:
    e = grid.element_bytes(plan, precision)
    return e, e, (grid.FP8_OUT_BYTES if precision.startswith("fp8") else e)


def predictions(plan: dict, registry: Registry, efficiency: float | None = None) -> list[dict]:
    eta = plan["prediction"]["efficiency"] if efficiency is None else efficiency
    rows = []
    for device in plan["devices"]:
        bw = registry.bandwidth(device)
        for point in grid.all_points(plan, device):
            precision = point["precision"]
            if point["kind"] in ("bandwidth", "babelstream"):
                key, fallback, peak = "none", False, math.nan
                t = {"compute_s": 0.0, "memory_s": point["bytes"] / bw, "time_s": point["bytes"] / bw,
                     "bound": "memory"}
            else:
                key, fallback = registry.rate_key(device, precision)
                peak = registry.peak_flops(device, precision)
                t = registry.time(point["flops"], point["bytes"], peak * eta, bw)
            rows.append({"device": device, "point_id": point["id"], "unit": point["unit"], "kind": point["kind"],
                         "precision": precision, "flops": point["flops"], "bytes": point["bytes"], "rate_key": key,
                         "fallback": fallback, "peak_tflops": peak / 1e12, "efficiency": eta,
                         "bandwidth_gbs": bw / 1e9, **t})
    return rows


def knees(plan: dict, registry: Registry, efficiency: float | None = None) -> list[dict]:
    eta = plan["prediction"]["efficiency"] if efficiency is None else efficiency
    rows = []
    for device in plan["devices"]:
        bw = registry.bandwidth(device)
        for model_key, model in plan["models"].items():
            for precision in grid.device_precisions(plan, device, ["fp16", "bf16", "fp8"]):
                key, fallback = registry.rate_key(device, precision)
                peak = registry.peak_flops(device, precision)
                a, w, o = gemm_byte_sizes(plan, precision)
                for matrix in plan["gemm_shapes"]["matrices"]:
                    n, k = grid.model_matrices(model)[matrix]
                    rows.append({"device": device, "model": model_key, "matrix": matrix, "precision": precision,
                                 "rate_key": key, "fallback": fallback, "peak_tflops": peak / 1e12,
                                 "efficiency": eta, "bandwidth_gbs": bw / 1e9,
                                 "knee_m": knee_m(n, k, a, w, o, peak * eta, bw)})
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in row.items()})


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    plan = grid.load_plan()
    registry = Registry(plan)
    out = Path(argv[1])
    os.makedirs(out, exist_ok=True)
    rows = predictions(plan, registry)
    write_csv(out / "predictions_registry.csv", FIELDS, rows)
    write_csv(out / "knees_registry.csv", KNEE_FIELDS, knees(plan, registry))
    print(f"{len(rows)} predictions written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
