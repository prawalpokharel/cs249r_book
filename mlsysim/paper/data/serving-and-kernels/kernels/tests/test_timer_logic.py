"""The CUDA path of suite.timing.Timer against a simulated GPU clock.

The Mac has no GPU, so this fake models what matters for the method choice: the
host spends `host_s` per call, the GPU spends `gpu_s` per kernel, events record the
GPU's position in its queue, and a graph replay runs its launches back to back.
"""

import math
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

KERNELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KERNELS))

from suite import timing  # noqa: E402

CFG = {"warmup_min_iters": 10, "warmup_min_s": 0.5, "timed_min_iters": 30, "timed_min_s": 0.5, "max_iters": 20000,
       "short_kernel_s": 5e-3, "graph_launches": 100, "graph_replay_min_s": 5e-3, "probe_min_s": 1e-3,
       "stored_max": 2000}


class Clock:
    def __init__(self, host_s, gpu_s, replay_host_s=5e-6):
        self.replay_host_s = replay_host_s  # host time to launch one graph replay
        self.host = 0.0
        self.gpu = 0.0
        self.host_s = host_s
        self.gpu_s = gpu_s
        self.capturing = None
        self.calls = 0

    def kernel(self):
        self.calls += 1
        if self.capturing is not None:
            self.capturing.launches += 1
            return
        self.host += self.host_s
        self.gpu = max(self.gpu, self.host) + self.gpu_s


class FakeEvent:
    def __init__(self, clock):
        self.clock = clock
        self.t = None

    def record(self):
        self.clock.host += 1e-6
        self.clock.gpu = max(self.clock.gpu, self.clock.host)
        self.t = self.clock.gpu

    def elapsed_time(self, other):
        return (other.t - self.t) * 1e3


class FakeGraph:
    def __init__(self, clock, fail):
        self.clock = clock
        self.launches = 0
        self.fail = fail

    def replay(self):
        self.clock.host += self.clock.replay_host_s
        self.clock.gpu = max(self.clock.gpu, self.clock.host) + self.launches * self.clock.gpu_s


def fake_torch(clock, capture_fails=False):
    class Cuda:
        @staticmethod
        def synchronize():
            clock.host = max(clock.host, clock.gpu)

        @staticmethod
        def Event(enable_timing=True):
            return FakeEvent(clock)

        class Stream:
            def wait_stream(self, other):
                pass

        @staticmethod
        def current_stream():
            return Cuda.Stream()

        @staticmethod
        @contextmanager
        def stream(s):
            yield

        @staticmethod
        def CUDAGraph():
            return FakeGraph(clock, capture_fails)

        @staticmethod
        @contextmanager
        def graph(g):
            if g.fail:
                raise RuntimeError("operation not permitted when stream is capturing")
            clock.capturing = g
            try:
                yield
            finally:
                clock.capturing = None

    class Torch:
        cuda = Cuda

    return Torch


class FakeTime:
    def __init__(self, clock):
        self.clock = clock

    def perf_counter(self):
        return self.clock.host

    def monotonic_ns(self):
        return int(self.clock.host * 1e9)


@pytest.fixture
def make_timer(monkeypatch):
    def make(host_s, gpu_s, capture_fails=False, profile_fails=False, profile_empty=False, replay_host_s=5e-6):
        clock = Clock(host_s, gpu_s, replay_host_s)
        monkeypatch.setattr(timing, "time", FakeTime(clock))
        timer = timing.Timer(fake_torch(clock, capture_fails), "cuda", CFG)

        def profile(fn, copies, offset, wall):
            if profile_fails:
                raise RuntimeError("CUPTI unavailable")
            if profile_empty:  # the B300 under gVisor: the profiler ran and recorded no kernel
                return {"kernels": [], "kernel_s": math.nan, "profiled_calls": 1, "kernel_launches_per_call": 0.0}
            return {"kernels": ["k"], "kernel_s": gpu_s, "profiled_calls": 1, "kernel_launches_per_call": 1.0}
        monkeypatch.setattr(timer, "profile", profile)
        return timer, clock
    return make


def test_host_bound_short_kernel_gets_graph_and_its_gpu_time(make_timer):
    timer, clock = make_timer(host_s=80e-6, gpu_s=5e-6)
    rec = timer.measure(lambda i: clock.kernel(), copies=1)
    assert rec["warmup_wall_per_iter_s"] > 50e-6  # a wall-time rule at the original line would pick events
    assert rec["mode"] == "graph" and rec["graph_launches"] == 100
    assert math.isclose(rec["median_s"], 5e-6, rel_tol=1e-6)
    replay_s = 100 * 5e-6
    assert rec["iters"] >= math.ceil(CFG["timed_min_s"] / replay_s)
    assert rec["graph_warmup_replays"] >= math.ceil(CFG["warmup_min_s"] / replay_s)
    assert rec["timed_end_ns"] > rec["timed_start_ns"]


def test_long_kernel_gets_events(make_timer):
    timer, clock = make_timer(host_s=10e-6, gpu_s=7e-3)
    rec = timer.measure(lambda i: clock.kernel(), copies=1)
    assert rec["mode"] == "events"
    assert math.isclose(rec["median_s"], 7e-3, rel_tol=0.05)
    assert rec["iters"] >= CFG["timed_min_iters"]


@pytest.mark.parametrize("gpu_s, launches", [(57e-6, 88), (150e-6, 34), (543e-6, 10), (4.1e-3, 2)])
def test_kernels_under_the_line_get_graphs_sized_from_device_time(make_timer, gpu_s, launches):
    """2026-12-19 A100 pilot (gVisor): about 170 microseconds of host time per event-loop iteration
    inflated event times up to 3.1 times, so every kernel under 5 ms is timed from a graph."""
    timer, clock = make_timer(host_s=170e-6, gpu_s=gpu_s)
    rec = timer.measure(lambda i: clock.kernel(), copies=1, compare=True)
    assert rec["mode"] == "graph" and rec["graph_launches"] == launches
    assert math.isclose(rec["median_s"], gpu_s, rel_tol=1e-6)
    assert rec["alt"]["mode"] == "events"
    if gpu_s < 170e-6:
        assert rec["alt"]["median_s"] > 1.1 * gpu_s  # the GPU waits for the host between event pairs


def test_graph_launches_cover_every_copy(make_timer):
    timer, _ = make_timer(host_s=10e-6, gpu_s=1e-3)
    assert timer.graph_launches(copies=161, per_call_s=5e-6) == 161
    assert timer.graph_launches(copies=3, per_call_s=4.9e-3) == 3
    assert timer.graph_launches(copies=1, per_call_s=math.nan) == 100


def test_capture_failure_falls_back_to_events_and_records_it(make_timer):
    timer, clock = make_timer(host_s=10e-6, gpu_s=5e-6, capture_fails=True)
    rec = timer.measure(lambda i: clock.kernel(), copies=1)
    assert rec["mode"] == "events" and "graph_error" in rec


def test_profiler_failure_falls_back_to_a_graph_probe(make_timer):
    timer, clock = make_timer(host_s=10e-6, gpu_s=5e-6, profile_fails=True)
    rec = timer.measure(lambda i: clock.kernel(), copies=1)
    assert math.isnan(rec["kernel_s"]) and "profile_error" in rec
    assert rec["mode"] == "graph" and math.isclose(rec["probe_s"], 5e-6, rel_tol=0.05)


@pytest.mark.parametrize("gpu_s, mode", [(5e-6, "graph"), (57e-6, "graph"), (543e-6, "graph"), (7e-3, "events")])
def test_empty_profile_gets_device_time_from_the_probe(make_timer, gpu_s, mode):
    """2026-12-19 B300 smoke: no kernel activity, and wall time (host-bound under gVisor) picked events
    for nearly every point. The probe grows its graph until the host cost of a replay no longer counts."""
    timer, clock = make_timer(host_s=170e-6, gpu_s=gpu_s, profile_empty=True, replay_host_s=150e-6)
    rec = timer.measure(lambda i: clock.kernel(), copies=1)
    assert math.isnan(rec["kernel_s"]) and rec["mode"] == mode
    assert math.isclose(rec["probe_s"], gpu_s, rel_tol=0.05)
    assert math.isclose(rec["median_s"], gpu_s, rel_tol=0.05)


def test_probe_capture_failure_falls_back_to_wall_time(make_timer):
    timer, clock = make_timer(host_s=10e-6, gpu_s=5e-6, profile_empty=True, capture_fails=True)
    rec = timer.measure(lambda i: clock.kernel(), copies=1)
    assert "probe_error" in rec and "probe_s" not in rec


def test_compare_times_the_other_method(make_timer):
    timer, clock = make_timer(host_s=80e-6, gpu_s=5e-6)
    rec = timer.measure(lambda i: clock.kernel(), copies=1, compare=True)
    assert rec["mode"] == "graph" and rec["alt"]["mode"] == "events"
    assert rec["alt"]["median_s"] > 10 * rec["median_s"]  # events include the host gap on a host-bound point


def test_context_is_entered_once_and_copies_rotate(make_timer):
    timer, clock = make_timer(host_s=10e-6, gpu_s=200e-6)
    entered, seen = [], set()

    @contextmanager
    def context():
        entered.append(1)
        yield

    def fn(i):
        seen.add(i)
        clock.kernel()

    rec = timer.measure(fn, copies=4, context=context)
    assert entered == [1]
    assert seen == {0, 1, 2, 3} and rec["copies"] == 4


def test_compare_graph_on_a_long_kernel_uses_few_replays(make_timer):
    timer, clock = make_timer(host_s=10e-6, gpu_s=7e-3)
    rec = timer.measure(lambda i: clock.kernel(), copies=1, compare=True)
    assert rec["mode"] == "events" and rec["alt"]["mode"] == "graph"
    assert rec["alt"]["graph_launches"] == 1  # one 7 ms launch already exceeds graph_replay_min_s
    assert rec["alt"]["iters"] == math.ceil(CFG["timed_min_s"] / 7e-3)
    assert math.isclose(rec["alt"]["median_s"], 7e-3, rel_tol=1e-6)
