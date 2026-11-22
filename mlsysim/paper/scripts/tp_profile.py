"""Summarize a torch-profiler trace of one vLLM generation into decode-step kernel time by category.

Standard library only. ``measure_tp_decode.py`` profiles one short generation per
batch after an engine's timed trials and calls ``summarize`` on each rank's trace.

vLLM runs prefill eagerly and replays a CUDA graph for every decode step, so each
``cudaGraphLaunch`` on the host is one decode step, and the kernels it ran carry
its correlation id. For each step the summary gives:

* the graph's span on the GPU, from its first kernel start to its last kernel end;
* kernel time inside the graph by category, and the idle time inside the span;
* the time from the end of one step's graph to the start of the next, and the
  kernels launched eagerly in that gap (logits, sampling, the logits gather);
* the step period, from one graph's first kernel to the next graph's first kernel.

Values are medians over steps, in microseconds. Profiling slows the host, so the
periods are longer than unprofiled ITL; the per-category kernel times are the
useful part.
"""

from __future__ import annotations

import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path

CATEGORIES = ("collective", "attention", "gemm", "other")
_COLLECTIVE = ("cross_device_reduce", "allreduce", "all_reduce", "nccl", "allgather", "all_gather")
_ATTENTION = ("flash", "fmha", "attn", "attention", "reshape_and_cache")
_GEMM = ("gemm", "gemv", "cutlass", "xmma", "cublas", "nvjet", "matmul", "splitkreduce", "wgmma")


def category(kernel_name: str) -> str:
    """Kernel category from its name; collectives and attention are checked before GEMMs."""
    name = kernel_name.lower()
    for label, keys in (("collective", _COLLECTIVE), ("attention", _ATTENTION), ("gemm", _GEMM)):
        if any(key in name for key in keys):
            return label
    return "other"


def load(path: Path) -> dict:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return json.load(handle)


def _median(values) -> float | None:
    values = list(values)
    return statistics.median(values) if values else None


def summarize(path: Path, decode_steps: int | None = None) -> dict:
    """Per-step summary of one rank's trace; see the module docstring."""
    events = load(path).get("traceEvents", [])
    kernels = [e for e in events if e.get("ph") == "X" and e.get("cat") == "kernel"]
    launches = {e["args"]["correlation"] for e in events
                if e.get("ph") == "X" and e.get("cat") in ("cuda_runtime", "cuda_driver")
                and "GraphLaunch" in e.get("name", "") and "correlation" in e.get("args", {})}
    totals = defaultdict(float)
    for k in kernels:
        totals[category(k.get("name", ""))] += float(k.get("dur", 0.0))
    summary = {"kernels": len(kernels), "graph_launches": len(launches),
               "kernel_us_total": {c: totals.get(c, 0.0) for c in CATEGORIES}}
    by_launch = defaultdict(list)
    eager = []
    for k in kernels:
        correlation = k.get("args", {}).get("correlation")
        (by_launch[correlation] if correlation in launches else eager).append(k)
    steps = sorted(by_launch.values(), key=lambda ks: min(float(k["ts"]) for k in ks))
    summary["graph_steps_with_kernels"] = len(steps)
    if decode_steps is not None:
        summary["expected_decode_steps"] = decode_steps
    if not steps:
        return summary
    eager.sort(key=lambda k: float(k["ts"]))
    rows = []
    for i, ks in enumerate(steps):
        start = min(float(k["ts"]) for k in ks)
        end = max(float(k["ts"]) + float(k.get("dur", 0.0)) for k in ks)
        busy = defaultdict(float)
        for k in ks:
            busy[category(k.get("name", ""))] += float(k.get("dur", 0.0))
        row = {"span": end - start, "idle_in_graph": max(0.0, end - start - sum(busy.values())),
               **{f"graph_{c}": busy.get(c, 0.0) for c in CATEGORIES}}
        if i + 1 < len(steps):
            next_start = min(float(k["ts"]) for k in steps[i + 1])
            between = defaultdict(float)
            for k in eager:
                if end <= float(k["ts"]) < next_start:
                    between[category(k.get("name", ""))] += float(k.get("dur", 0.0))
            row.update(period=next_start - start, gap=next_start - end,
                       gap_idle=max(0.0, next_start - end - sum(between.values())),
                       **{f"between_{c}": between.get(c, 0.0) for c in CATEGORIES})
        rows.append(row)
    keys = sorted({key for row in rows for key in row})
    summary["median_us"] = {key: _median(row[key] for row in rows if key in row) for key in keys}
    return summary
