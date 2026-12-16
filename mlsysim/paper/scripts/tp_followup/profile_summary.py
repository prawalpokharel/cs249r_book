"""Summarize one configuration's short profile, every rank's trace, into per-step GPU times.

Standard library only, so it runs on the pod right after a profile window. Each
decode step replays one CUDA graph. Kernels and copies with the correlation id
of a ``cudaGraphLaunch`` form that step's forward block. Everything else on the GPU
between two forward blocks (logits GEMM and gather, sampling, copies, the input
broadcast) is "outside" work.

Per step it gives, in ms:

* ``forward_span_min``: first kernel start to last kernel end of the forward block,
  minimum over ranks. It is built like the span Gm (X - L), and the design's level
  check compares the two.
* ``forward_busy``: the busy time inside the forward block (union of intervals),
  minimum over ranks. It leaves out the idle gaps between kernels inside the graph.
* ``outside``: Go = Gt + Gp, the GPU time outside the forward on the critical path.
  It is rank 0's busy time between two forward blocks, with each collective kernel
  (broadcast, gather) counted at its minimum duration over ranks, because on the
  other ranks it also waits for a slower host.
* ``outside_tail`` (Gt) and ``outside_pre`` (Gp): ``outside`` split at the last
  device-to-host copy of the gap, which ends sampling.
* ``launch_call``, ``launch_wait``, ``launch_wait_share``: on the rank with the shortest
  forward span, the host time in the graph launch call, the time the GPU is idle between the
  start of that call and the graph's first kernel, and their ratio (at most 1), as medians. A
  ratio of 1 means the GPU idles for the whole call. The profiler makes the call longer, so
  the analysis uses only the ratio.
* ``period``: rank 0's time from one forward block's start to the next.

Profiles give kernel durations correctly even when the profiler slows the host, so
only busy times are taken from them. Means are over the steps of the window.
"""

from __future__ import annotations

import bisect
import gzip
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path

ACTIVITY = ("kernel", "gpu_memcpy", "gpu_memset")
CATEGORIES = ("collective", "attention", "gemm", "memcpy", "other")
_COLLECTIVE = ("cross_device_reduce", "allreduce", "all_reduce", "nccl", "allgather", "all_gather", "broadcast",
               "reduce_scatter", "reducescatter", "multimem", "one_shot", "two_shot")
_ATTENTION = ("flash", "fmha", "attn", "attention", "reshape_and_cache")
_GEMM = ("gemm", "gemv", "cutlass", "xmma", "cublas", "nvjet", "matmul", "splitkreduce", "wgmma")


def category(event: dict) -> str:
    if event.get("cat") in ("gpu_memcpy", "gpu_memset"):
        return "memcpy"
    name = event.get("name", "").lower()
    for label, keys in (("collective", _COLLECTIVE), ("attention", _ATTENTION), ("gemm", _GEMM)):
        if any(key in name for key in keys):
            return label
    return "other"


def is_d2h(event: dict) -> bool:
    name = event.get("name", "")
    return event.get("cat") == "gpu_memcpy" and ("DtoH" in name or "Device -> Pageable" in name
                                                  or "Device -> Pinned" in name)


def load(path: Path) -> list[dict]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return json.load(handle).get("traceEvents", [])


def union_us(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def rank_steps(events: list[dict]) -> list[dict]:
    """Forward blocks in time order, each with the outside activities that follow it."""
    activity = [e for e in events if e.get("ph") == "X" and e.get("cat") in ACTIVITY]
    launches = {e["args"]["correlation"]: e for e in events
                if e.get("ph") == "X" and e.get("cat") in ("cuda_runtime", "cuda_driver")
                and "GraphLaunch" in e.get("name", "") and "correlation" in e.get("args", {})}
    blocks = defaultdict(list)
    outside = []
    for e in activity:
        corr = e.get("args", {}).get("correlation")
        (blocks[corr] if corr in launches else outside).append(e)
    ordered = sorted(blocks.values(), key=lambda es: min(float(e["ts"]) for e in es))
    outside.sort(key=lambda e: float(e["ts"]))
    # The latest end of any earlier GPU activity, to see whether the GPU was idle when a launch began.
    timeline = sorted((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0.0))) for e in activity)
    starts = [a for a, _ in timeline]
    latest = list(itertools.accumulate((b for _, b in timeline), max))
    steps = []
    for i, es in enumerate(ordered):
        start = min(float(e["ts"]) for e in es)
        end = max(float(e["ts"]) + float(e.get("dur", 0.0)) for e in es)
        by_cat = defaultdict(float)
        for e in es:
            by_cat[category(e)] += float(e.get("dur", 0.0))
        step = {"start": start, "end": end, "span": end - start,
                "busy": union_us([(float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0.0))) for e in es]),
                "categories": {c: by_cat.get(c, 0.0) for c in CATEGORIES}}
        launch = launches[es[0]["args"]["correlation"]]
        step["launch_call"] = float(launch.get("dur", 0.0))
        before = bisect.bisect_left(starts, start)
        idle_from = max(float(launch["ts"]), latest[before - 1]) if before else float(launch["ts"])
        step["launch_wait"] = max(0.0, start - idle_from)
        if i + 1 < len(ordered):
            nxt = min(float(e["ts"]) for e in ordered[i + 1])
            step["next_start"] = nxt
            step["gap"] = [e for e in outside if end <= float(e["ts"]) < nxt]
        steps.append(step)
    return steps


def summarize(paths: list[Path]) -> dict:
    """Summary over every rank's trace of one profile window; ranks are ordered by their file's rank number."""
    ranks = {}
    for path in paths:
        name = Path(path).name
        rank = int(name.split(".")[0].removeprefix("rank"))
        ranks[rank] = rank_steps(load(path))
    if 0 not in ranks:
        return {"error": "no rank 0 trace", "ranks": sorted(ranks)}
    counts = {r: len(s) for r, s in ranks.items()}
    n = min(counts.values())
    out = {"ranks": sorted(ranks), "graph_steps_by_rank": counts, "steps": n}
    if n < 2:
        out["error"] = "fewer than two graph steps"
        return out
    order = sorted(ranks)
    forward_busy, forward_span, outside, tail, pre, period, gap_idle = [], [], [], [], [], [], []
    coll_rank0, coll_min, categories = [], [], defaultdict(list)
    launch_call, launch_wait, launch_share = [], [], []
    for i in range(n):
        busy = {r: ranks[r][i]["busy"] for r in order}
        least = min(busy, key=busy.get)
        forward_busy.append(busy[least])
        forward_span.append(min(ranks[r][i]["span"] for r in order))
        last = min((ranks[r][i] for r in order), key=lambda s: s["span"])
        launch_call.append(last["launch_call"])
        launch_wait.append(last["launch_wait"])
        if last["launch_call"] > 0:  # the part of the launch call with the GPU idle
            launch_share.append(min(1.0, max(0.0, last["launch_wait"] / last["launch_call"])))
        for c, v in ranks[least][i]["categories"].items():
            categories[c].append(v)
        if i + 1 >= n:
            continue
        gaps = {r: ranks[r][i]["gap"] for r in order}
        r0 = gaps[0]
        colls = {r: [e for e in g if category(e) == "collective"] for r, g in gaps.items()}
        # Collective kernels in a gap are matched across ranks by their order in the gap.
        coll_durations = []
        for j, e in enumerate(colls[0]):
            others = [float(colls[r][j].get("dur", 0.0)) for r in order if j < len(colls[r])]
            coll_durations.append((float(e.get("dur", 0.0)), min(others)))
        last_d2h = max((float(e["ts"]) for e in r0 if is_d2h(e)), default=None)
        tail_events = [e for e in r0 if last_d2h is not None and float(e["ts"]) <= last_d2h]
        pre_events = [e for e in r0 if last_d2h is None or float(e["ts"]) > last_d2h]

        def critical(events):
            plain = [(float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0.0))) for e in events
                     if category(e) != "collective"]
            idx = {id(e): k for k, e in enumerate(colls[0])}
            mins = sum(coll_durations[idx[id(e)]][1] for e in events if id(e) in idx)
            return union_us(plain) + mins

        t, p = critical(tail_events), critical(pre_events)
        tail.append(t)
        pre.append(p)
        outside.append(t + p)
        coll_rank0.append(sum(a for a, _ in coll_durations))
        coll_min.append(sum(b for _, b in coll_durations))
        step0 = ranks[0][i]
        period.append(step0["next_start"] - step0["start"])
        gap_idle.append(step0["next_start"] - step0["end"]
                        - union_us([(float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0.0))) for e in r0]))

    def ms(values):
        return statistics.fmean(values) / 1000.0 if values else None

    out.update(
        forward_busy_ms=ms(forward_busy), forward_span_min_ms=ms(forward_span), outside_ms=ms(outside),
        outside_tail_ms=ms(tail), outside_pre_ms=ms(pre), period_ms=ms(period),
        period_median_ms=statistics.median(period) / 1000.0, gap_idle_rank0_ms=ms(gap_idle),
        gap_collectives_rank0_ms=ms(coll_rank0), gap_collectives_min_ms=ms(coll_min),
        forward_categories_ms={c: ms(v) for c, v in categories.items()},
        launch_call_ms=statistics.median(launch_call) / 1000.0, launch_wait_ms=statistics.median(launch_wait) / 1000.0,
        launch_wait_share=statistics.median(launch_share) if launch_share else None,
    )
    return out


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(summarize(args.traces), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
