"""Timing one kernel: CUDA events per iteration, or a CUDA graph for short kernels.

PLAN-C.md, "Timing":
- Every point is warmed up for at least `warmup_min_iters` iterations and
  `warmup_min_s` seconds, then profiled for a few calls. The profiler gives the
  kernels' own device time per call (`kernel_s`) and their names.
- The method is chosen from `kernel_s`, so host launch cost cannot move a point
  across the line. Kernels of at least `short_kernel_s`: CUDA events around every
  iteration, at least `timed_min_iters` iterations and `timed_min_s` of timing.
- Shorter kernels: a CUDA graph of back-to-back launches. A graph captures enough
  launches for `graph_replay_min_s` of device time, at most `graph_launches` and
  never fewer than the operand copies. Warm-up and timed replay counts are sized
  from the measured replay time, and each replay's time is divided by its launch
  count.
- The line was 50 microseconds until the 2026-12-19 A100 pilot. Runware runs
  containers under gVisor, where each iteration of the event loop cost about
  100 to 170 microseconds of host time. Event times were 3.1 times the device
  time at 57 microseconds, 1.4 times at 150 and 1.05 times at 540, and within
  0.2 percent from 4 milliseconds up. Graph replays matched the device time at
  every size, so the line moved to 5 milliseconds (HISTORY.md).
- When the profiler gives no device time (the B300 under gVisor recorded no
  kernel activity), `graph_probe` measures it from short graph replays and the
  record gets `probe_s`. Wall time picks the method only if that fails too.
- A context (the pinned SDPA backends) is entered once around the whole point.
- Iteration i uses operand copy i mod copies, so a point with several copies
  reads from HBM every time (grid.copies_needed).
- `compare=True` also times the point with the other method (PLAN-C.md: the
  fixed comparison points).
- The host monotonic clock is read around the timed loop (`timed_start_ns`,
  `timed_end_ns`), the same clock the telemetry sampler uses.

On a CPU device (tests only) the same loop runs with perf_counter.
"""

from __future__ import annotations

import base64
import math
import statistics
import time
import zlib
from array import array
from contextlib import nullcontext


def encode_floats(values) -> dict:
    """float32, zlib, base64. Stored timings and telemetry use this form."""
    packed = array("f", [float(v) for v in values]).tobytes()
    return {"dtype": "float32", "n": len(values), "zlib_b64": base64.b64encode(zlib.compress(packed, 6)).decode()}


def decode_floats(blob: dict) -> list[float]:
    data = zlib.decompress(base64.b64decode(blob["zlib_b64"]))
    values = array("f")
    values.frombytes(data)
    if len(values) != blob["n"]:
        raise ValueError(f"expected {blob['n']} values, decoded {len(values)}")
    return values.tolist()


def thin(values: list[float], keep: int) -> list[float]:
    """At most `keep` values, evenly spaced over the run, first and last included."""
    if len(values) <= keep:
        return list(values)
    step = (len(values) - 1) / (keep - 1)
    return [values[round(i * step)] for i in range(keep)]


def summarize(times: list[float]) -> dict:
    ordered = sorted(times)
    q = statistics.quantiles(ordered, n=4, method="inclusive") if len(ordered) > 1 else [ordered[0]] * 3
    return {"median_s": statistics.median(ordered), "q1_s": q[0], "q3_s": q[2], "min_s": ordered[0],
            "max_s": ordered[-1], "iters": len(ordered)}


# Kineto device activities that are GPU work. Annotations on the device timeline would count twice.
DEVICE_WORK = {"kernel", "gpu_memcpy", "gpu_memset"}


class Timer:
    def __init__(self, torch, device: str, timing: dict):
        self.torch = torch
        self.device = device
        self.cfg = timing
        self.cuda = device == "cuda"

    def _sync(self):
        if self.cuda:
            self.torch.cuda.synchronize()

    def _wall_run(self, fn, start: int, count: int, copies: int) -> float:
        self._sync()
        t0 = time.perf_counter()
        for i in range(count):
            fn((start + i) % copies)
        self._sync()
        return time.perf_counter() - t0

    def warmup(self, fn, copies: int) -> tuple[int, float]:
        """Run until both warm-up minimums are met. Returns (iterations, wall seconds per iteration)."""
        iters, spent, batch = 0, 0.0, max(1, self.cfg["warmup_min_iters"])
        while iters < self.cfg["warmup_min_iters"] or spent < self.cfg["warmup_min_s"]:
            spent += self._wall_run(fn, iters, batch, copies)
            iters += batch
            per = spent / iters
            left = math.ceil((self.cfg["warmup_min_s"] - spent) / per) if per > 0 else 1
            batch = max(1, min(self.cfg["max_iters"], left))
        return iters, spent / iters

    def _count(self, per_iter: float) -> int:
        need = math.ceil(self.cfg["timed_min_s"] / per_iter) if per_iter > 0 else self.cfg["max_iters"]
        return int(min(self.cfg["max_iters"], max(self.cfg["timed_min_iters"], need)))

    def profile(self, fn, copies: int, offset: int, wall_per_iter: float, limit: int = 8) -> dict:
        """Device time of the kernels one call launches, summed per call, median over a few calls."""
        from torch.profiler import ProfilerActivity, profile

        torch = self.torch
        calls = int(max(1, min(5, math.ceil(0.2 / wall_per_iter) if wall_per_iter > 0 else 5)))
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for i in range(calls):
                fn((offset + i) % copies)
                torch.cuda.synchronize()
        kernels = sorted((e for e in prof.events() if str(getattr(e, "device_type", "")).upper().endswith("CUDA")
                          and getattr(e, "activity_type", "kernel") in DEVICE_WORK),
                         key=lambda e: e.time_range.start)
        names = []
        for event in kernels:
            if event.name not in names:
                names.append(event.name)
        total_us = sum(e.time_range.elapsed_us() for e in kernels)
        return {"kernels": names[:limit], "kernel_s": total_us / 1e6 / calls if kernels else math.nan,
                "profiled_calls": calls, "kernel_launches_per_call": len(kernels) / calls}

    def _events(self, fn, iters: int, copies: int, offset: int) -> list[float]:
        cuda = self.torch.cuda
        starts = [cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            starts[i].record()
            fn((offset + i) % copies)
            ends[i].record()
        cuda.synchronize()
        return [s.elapsed_time(e) / 1e3 for s, e in zip(starts, ends, strict=True)]

    def _cpu(self, fn, iters: int, copies: int, offset: int) -> list[float]:
        out = []
        for i in range(iters):
            t0 = time.perf_counter()
            fn((offset + i) % copies)
            out.append(time.perf_counter() - t0)
        return out

    def _replays(self, graph, count: int) -> list[float]:
        cuda = self.torch.cuda
        starts = [cuda.Event(enable_timing=True) for _ in range(count)]
        ends = [cuda.Event(enable_timing=True) for _ in range(count)]
        for i in range(count):
            starts[i].record()
            graph.replay()
            ends[i].record()
        cuda.synchronize()
        return [s.elapsed_time(e) / 1e3 for s, e in zip(starts, ends, strict=True)]

    def graph_launches(self, copies: int, per_call_s: float | None) -> int:
        """Launches in one graph: enough for graph_replay_min_s of device time, at most
        graph_launches, and at least `copies`, so every operand copy is used."""
        want = self.cfg["graph_launches"]
        if per_call_s is not None and math.isfinite(per_call_s) and per_call_s > 0:
            want = min(want, math.ceil(self.cfg["graph_replay_min_s"] / per_call_s))
        return int(max(copies, want, 1))

    def _capture(self, fn, copies: int, launches: int):
        """Warm up on a side stream, then capture `launches` back-to-back calls in one graph."""
        torch = self.torch
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for i in range(3):
                fn(i % copies)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for j in range(launches):
                fn(j % copies)
        return graph

    def graph_probe(self, fn, copies: int, rounds: int = 4) -> tuple[float, int]:
        """Device time per call from short graph replays. Returns (seconds per call, launches).

        Used when the profiler gives no device time. On the B300 under gVisor it recorded
        no kernel activity at all (2026-12-19 pilot). A replay is host-bound until its
        device work outlasts the host's cost of launching it, so the launch count grows
        until a replay takes at least probe_min_s or reaches the graph_launches cap.
        """
        cap = max(copies, self.cfg["graph_launches"])
        launches = max(copies, 1)
        for _ in range(rounds):
            graph = self._capture(fn, copies, launches)
            try:
                replay_s = statistics.median(self._replays(graph, 3))
            finally:
                del graph
            if replay_s >= self.cfg["probe_min_s"] or launches >= cap:
                break
            launches = int(min(cap, math.ceil(launches * 2 * self.cfg["probe_min_s"] / replay_s)))
        return replay_s / launches, launches

    def _graph(self, fn, copies: int, short: bool = False,
               per_call_s: float | None = None) -> tuple[list[float], dict]:
        """Capture back-to-back launches, warm up by replay time, then time replays.

        short=True (the second method on a comparison point) times only enough replays
        for timed_min_s, at least 3, so a long kernel does not take 30 long replays.
        """
        launches = self.graph_launches(copies, per_call_s)
        graph = self._capture(fn, copies, launches)
        try:
            replay_s = statistics.median(self._replays(graph, 3))
            warm = int(min(self.cfg["max_iters"], max(3, math.ceil(self.cfg["warmup_min_s"] / replay_s))))
            self._replays(graph, warm)
            count = self._count(replay_s)
            if short:
                count = int(min(count, max(3, math.ceil(self.cfg["timed_min_s"] / replay_s))))
            t0 = time.monotonic_ns()
            times = self._replays(graph, count)
            t1 = time.monotonic_ns()
        finally:
            del graph
        info = {"graph_launches": launches, "graph_warmup_replays": warm, "timed_start_ns": t0, "timed_end_ns": t1}
        return [t / launches for t in times], info

    def _timed_events(self, fn, copies: int, offset: int, per_iter: float) -> tuple[list[float], dict]:
        t0 = time.monotonic_ns()
        times = self._events(fn, self._count(per_iter), copies, offset)
        return times, {"timed_start_ns": t0, "timed_end_ns": time.monotonic_ns()}

    def _method(self, mode: str, fn, copies: int, offset: int, per_iter: float,
                short: bool = False, per_call_s: float | None = None) -> tuple[list[float], dict]:
        if mode == "graph":
            return self._graph(fn, copies, short, per_call_s)
        return self._timed_events(fn, copies, offset, per_iter)

    def measure(self, fn, copies: int, context=None, compare: bool = False) -> dict:
        """Warm up, profile, pick the method, time. Returns a summary and the stored iteration times."""
        with (context() if context is not None else nullcontext()):
            warm_iters, wall_per = self.warmup(fn, copies)
            record = {"warmup_iters": warm_iters, "warmup_wall_per_iter_s": wall_per, "copies": copies}
            if not self.cuda:
                t0 = time.monotonic_ns()
                times = self._cpu(fn, self._count(wall_per), copies, warm_iters)
                record.update(mode="cpu", timed_start_ns=t0, timed_end_ns=time.monotonic_ns())
            else:
                try:
                    record.update(self.profile(fn, copies, warm_iters, wall_per))
                except Exception as error:
                    self._sync()
                    record.update(kernel_s=math.nan, profile_error=f"{type(error).__name__}: {error}"[:300])
                gpu_per = record["kernel_s"]
                if not math.isfinite(gpu_per):
                    try:
                        gpu_per, record["probe_launches"] = self.graph_probe(fn, copies)
                        record["probe_s"] = gpu_per
                    except Exception as error:  # a kernel that cannot be captured: wall time picks the method
                        self._sync()
                        record["probe_error"] = f"{type(error).__name__}: {error}"[:300]
                        gpu_per = wall_per
                mode = "graph" if gpu_per < self.cfg["short_kernel_s"] else "events"
                per_iter = gpu_per if mode == "graph" else wall_per
                try:
                    times, info = self._method(mode, fn, copies, warm_iters, per_iter, per_call_s=gpu_per)
                except Exception as error:  # a kernel that cannot be captured falls back to events
                    if mode != "graph":
                        raise
                    self._sync()
                    record["graph_error"] = f"{type(error).__name__}: {error}"[:300]
                    mode = "events"
                    times, info = self._timed_events(fn, copies, warm_iters, wall_per)
                record.update(info, mode=mode)
                if compare:
                    other = "events" if mode == "graph" else "graph"
                    try:
                        alt, alt_info = self._method(other, fn, copies, warm_iters, wall_per, short=True,
                                                     per_call_s=gpu_per)
                        record["alt"] = {"mode": other, **summarize(alt),
                                         **{k: v for k, v in alt_info.items() if not k.startswith("timed_")}}
                    except Exception as error:
                        self._sync()
                        record["alt"] = {"mode": other, "error": f"{type(error).__name__}: {error}"[:300]}
        record.update(summarize(times))
        record["times"] = encode_floats(thin(times, self.cfg["stored_max"]))
        return record
