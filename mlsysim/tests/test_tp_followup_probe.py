"""Tests for the follow-up test's vLLM probe plugin (paper/scripts/tp_followup/probe/).

vLLM and CUDA cannot run here. Fake ``torch`` and ``vllm`` modules stand in for both
vLLM versions with the call paths the plugin patches: vLLM 0.6.4's LLMEngine.step and
ModelRunner.execute_model, vLLM 0.35.0's EngineCore.step, Worker.execute_model and
Worker.sample_tokens, and torch.cuda.CUDAGraph.replay in both. A fake GPU clock moves
only when a fake kernel runs, so event times are exact.
"""

from __future__ import annotations

import gzip
import importlib
import json
import os
import sys
import types
from pathlib import Path

import pytest

from tests import tp_followup_fakes as fakes

PROBE = Path(__file__).resolve().parents[1] / "paper" / "scripts" / "tp_followup" / "probe"


# --------------------------------------------------------------------------- fakes


def sched(tokens: int, prefill: bool = False):
    """A stand-in for vLLM 0.35.0's SchedulerOutput. ``prefill`` is the fake's own flag."""
    return types.SimpleNamespace(total_num_scheduled_tokens=tokens, prefill=prefill)



class Clock:
    gpu_ms = 0.0


class FakeEvent:
    def __init__(self, enable_timing=False):
        self.t = None
        self.records = 0

    def record(self):
        self.t = Clock.gpu_ms
        self.records += 1

    def elapsed_time(self, end):
        return end.t - self.t

    def synchronize(self):
        pass


class FakeGraph:
    forward_ms = 2.0

    def replay(self):
        Clock.gpu_ms += self.forward_ms


class FakeProfile:
    def __init__(self, activities=None, **kwargs):
        self.started = self.stopped = False
        self.kwargs = kwargs

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def export_chrome_trace(self, path):
        Path(path).write_text(json.dumps({"traceEvents": [], "kwargs": self.kwargs}))


def fake_torch():
    torch = types.ModuleType("torch")
    cuda = types.ModuleType("torch.cuda")
    cuda.Event = FakeEvent
    cuda.CUDAGraph = type("CUDAGraph", (FakeGraph,), {})
    cuda.synchronize = lambda: None

    def _sleep(cycles):
        Clock.gpu_ms += cycles / 1e6

    cuda._sleep = _sleep
    cuda.current_device = lambda: 0
    cuda.current_stream = lambda: types.SimpleNamespace(cuda_stream=0)
    cuda.device_count = lambda: 2
    cuda.set_device = lambda d: None
    cuda.get_device_properties = lambda d: types.SimpleNamespace(uuid="GPU-fake")
    profiler = types.ModuleType("torch.profiler")
    profiler.profile = FakeProfile
    profiler.ProfilerActivity = types.SimpleNamespace(CUDA="CUDA", CPU="CPU")
    torch.cuda, torch.profiler = cuda, profiler
    return torch


def module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


def fake_vllm(version: str, torch, rank: int = 0):
    """Modules for one fake vLLM version; returns {module name: module}."""
    state = {"rank": rank}
    mods = {"vllm": module("vllm", __version__=version),
            "vllm.distributed": module("vllm.distributed", get_tensor_model_parallel_rank=lambda: state["rank"]),
            "vllm.distributed.parallel_state": module(
                "vllm.distributed.parallel_state",
                get_tp_group=lambda: types.SimpleNamespace(ca_comm=object(), pynccl_comm=None))}

    class Model:
        def modules(self):
            return [types.SimpleNamespace(impl=types.SimpleNamespace(get_name=lambda: "FLASH_ATTN"))]

    if version.startswith("0.6.4"):
        class LLMEngine:
            def step(self):
                return "stepped"

        class ModelRunner:
            def __init__(self):
                self.graph = torch.cuda.CUDAGraph()
                self.model = Model()

            def execute_model(self, decode=True):
                Clock.gpu_ms += 0.05  # input copies before the graph
                if decode:
                    self.graph.replay()
                else:
                    Clock.gpu_ms += 5.0  # an eager prefill
                Clock.gpu_ms += 0.2  # logits, gather and sampling
                return ["output"]

        class Worker:
            def __init__(self):
                self.model_runner = ModelRunner()
                self.cache_config = types.SimpleNamespace(num_gpu_blocks=100, block_size=16)

        mods["vllm.engine"] = module("vllm.engine")
        mods["vllm.engine.llm_engine"] = module("vllm.engine.llm_engine", LLMEngine=LLMEngine)
        mods["vllm.worker"] = module("vllm.worker")
        mods["vllm.worker.model_runner"] = module("vllm.worker.model_runner", ModelRunner=ModelRunner)
        mods["vllm.worker.worker"] = module("vllm.worker.worker", Worker=Worker)
    else:
        class EngineCore:
            def step(self):
                return "stepped"

            def step_with_batch_queue(self):
                return "queued"

        class Runner:
            def __init__(self):
                self.graph = torch.cuda.CUDAGraph()
                self.model = Model()

        class Worker:
            def __init__(self):
                self.model_runner = Runner()
                self.cache_config = types.SimpleNamespace(num_gpu_blocks=None, block_size=16)

            def execute_model(self, scheduler_output):
                if scheduler_output.total_num_scheduled_tokens == 0:
                    return None  # an empty batch: vLLM 0.35.0 runs no forward
                Clock.gpu_ms += 0.05
                for _ in range(3 if scheduler_output.prefill else 1):  # a piecewise prefill replays three graphs
                    self.model_runner.graph.replay()
                return None

            def sample_tokens(self, grammar=None):
                Clock.gpu_ms += 0.2
                return "sampled"

        mods["vllm.v1"] = module("vllm.v1")
        mods["vllm.v1.engine"] = module("vllm.v1.engine")
        mods["vllm.v1.engine.core"] = module("vllm.v1.engine.core", EngineCore=EngineCore)
        mods["vllm.v1.worker"] = module("vllm.v1.worker")
        mods["vllm.v1.worker.gpu_worker"] = module("vllm.v1.worker.gpu_worker", Worker=Worker)
    return mods, state


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A fresh probe package, fake torch, and a control file; returns a loader for one vLLM version."""
    for name in [n for n in sys.modules if n == "tp_decode_probe" or n.startswith("tp_decode_probe.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(PROBE))
    torch = fake_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    libcuda = fakes.FakeLibcuda(Clock)
    libcuda.install(monkeypatch)
    Clock.gpu_ms = 0.0
    path = tmp_path / "probe.ctl"

    def load(version="0.6.4.post1", rank=0, child=True):
        mods, state = fake_vllm(version, torch, rank)
        for name, mod in mods.items():
            monkeypatch.setitem(sys.modules, name, mod)
        probe = importlib.import_module("tp_decode_probe")
        control = importlib.import_module("tp_decode_probe.control")
        runtime = importlib.import_module("tp_decode_probe.runtime")
        monkeypatch.setattr(runtime.multiprocessing, "parent_process", lambda: object() if child else None)
        return types.SimpleNamespace(probe=probe, control=control, runtime=runtime, mods=mods, state=state,
                                     torch=torch, ctl=control.Control.create(path), path=path, libcuda=libcuda)

    return load


# --------------------------------------------------------------------------- control file


def test_control_file_knobs_slots_registry_and_reset(env):
    e = env()
    c = e.ctl
    c.set_knobs(spans_on=1, driver_delay_ns=5, gpu_sleep_cycles=7)
    assert c.knob_dict()["spans_on"] == 1 and c.knob_dict()["gpu_sleep_cycles"] == 7
    c.put(3, "pid", 42)
    c.add(3, "steps", 5)
    assert c.slots() == {3: {**c.slot(3)}} and c.slot(3)["steps"] == 5
    c.register(11, e.control.INSTALLED)
    assert c.registry() == [(11, e.control.INSTALLED)]
    other = e.control.Control(e.path)  # a second process's view
    assert other.slot(3)["steps"] == 5
    c.zero_counters()
    assert c.slot(3)["pid"] == 42 and c.slot(3)["steps"] == 0
    fresh = e.control.Control.create(e.path)
    assert fresh.slots() == {} and fresh.knobs() == (0,) * 8 and fresh.registry() == []


def test_control_file_rejects_foreign_file(env, tmp_path):
    e = env()
    bad = tmp_path / "bad"
    bad.write_bytes(bytes(e.control.SIZE))
    with pytest.raises(ValueError):
        e.control.Control(bad)


# --------------------------------------------------------------------------- loading


def test_register_does_nothing_without_the_control_file(env, monkeypatch):
    e = env()
    monkeypatch.delenv("TP_DECODE_PROBE_FILE", raising=False)
    original = e.mods["vllm.worker.model_runner"].ModelRunner.execute_model
    e.probe.register()
    assert e.mods["vllm.worker.model_runner"].ModelRunner.execute_model is original
    assert e.runtime._probe is None and e.ctl.registry() == []


def test_register_is_idempotent_and_never_raises(env, monkeypatch):
    e = env()
    monkeypatch.setenv("TP_DECODE_PROBE_FILE", str(e.path))
    for _ in range(3):
        e.probe.register()
    runner = e.mods["vllm.worker.model_runner"].ModelRunner
    assert getattr(runner.execute_model, "__tp_decode_probe__", False)
    assert not getattr(runner.execute_model.__wrapped__, "__tp_decode_probe__", False)  # wrapped once
    assert e.ctl.registry() == [(os.getpid(), e.control.INSTALLED)] * 3
    monkeypatch.setenv("TP_DECODE_PROBE_FILE", str(e.path) + ".missing")
    e.probe.register()  # an unreadable control file is swallowed


def test_unknown_vllm_version_patches_nothing(env, monkeypatch):
    e = env(version="0.7.0")
    monkeypatch.setenv("TP_DECODE_PROBE_FILE", str(e.path))
    e.probe.register()
    assert e.ctl.registry() == [(os.getpid(), e.control.UNKNOWN_VERSION)]
    problems = e.control.heartbeat_problems(e.ctl.slots(), e.ctl.registry(), e.control.V064, 1)
    assert any("load statuses" in p for p in problems)


def test_v035_front_end_patches_nothing(env, monkeypatch):
    e = env(version="0.35.0", child=False)
    monkeypatch.setenv("TP_DECODE_PROBE_FILE", str(e.path))
    worker = e.mods["vllm.v1.worker.gpu_worker"].Worker
    original = worker.execute_model
    e.probe.register()
    assert worker.execute_model is original and e.runtime._probe is None
    assert e.ctl.registry() == [(os.getpid(), e.control.INSTALLED)]


# --------------------------------------------------------------------------- vLLM 0.6.4


def _v064(env, monkeypatch, rank=0):
    e = env(rank=rank)
    monkeypatch.setenv("TP_DECODE_PROBE_FILE", str(e.path))
    e.probe.register()
    engine = e.mods["vllm.engine.llm_engine"].LLMEngine()
    worker = e.mods["vllm.worker.worker"].Worker()
    return e, engine, worker


def _generation(engine, runner, decode_steps):
    engine.step()
    runner.execute_model(decode=False)
    for _ in range(decode_steps):
        engine.step()
        runner.execute_model(decode=True)


def test_v064_spans_events_and_heartbeat(env, monkeypatch):
    e, engine, worker = _v064(env, monkeypatch)
    runner = worker.model_runner
    _generation(engine, runner, 3)
    slots = e.ctl.slots()
    assert slots[0]["steps"] == 4 and slots[1]["steps"] == 4 and slots[1]["rank"] == 0
    assert e.control.heartbeat_problems(slots, e.ctl.registry(), e.control.V064, 1) == []
    assert worker.tp_probe_arm(10) == 10
    e.ctl.set_knobs(spans_on=1)
    _generation(engine, runner, 3)
    e.ctl.set_knobs(spans_on=0)
    out = worker.tp_probe_collect()
    assert out["rank"] == 0 and len(out["steps"]) == 4
    prefill, *decode = out["steps"]
    assert prefill[1] is None and prefill[2] is None and prefill[4] == 0  # eager: no L, no X
    assert prefill[5] is None
    for (t_e, t_l, t_x, t_z, replays, launch) in decode:
        assert replays == 1 and launch >= 0.0
        assert t_l - t_e == pytest.approx(0.05) and t_x - t_l == pytest.approx(2.0)
        assert t_z - t_x == pytest.approx(0.2)
    periods = [b[1] - a[1] for a, b in zip(decode, decode[1:])]
    assert periods == pytest.approx([2.25, 2.25])
    assert worker.tp_probe_collect()["steps"] == []  # the ring was cleared
    _generation(engine, runner, 2)  # spans off: nothing recorded
    assert worker.tp_probe_collect()["steps"] == []


def test_v064_ring_overflow_is_counted(env, monkeypatch):
    e, engine, worker = _v064(env, monkeypatch)
    worker.tp_probe_arm(2)
    e.ctl.set_knobs(spans_on=1)
    _generation(engine, worker.model_runner, 3)
    assert len(worker.tp_probe_collect()["steps"]) == 2
    assert e.ctl.slot(1)["overflow"] == 2


def test_v064_driver_delay_and_gpu_sleep(env, monkeypatch):
    e, engine, worker = _v064(env, monkeypatch)
    worker.tp_probe_arm(10)
    e.ctl.set_knobs(spans_on=1, gpu_sleep_cycles=1_000_000, driver_delay_ns=2_000_000)
    import time

    start = time.perf_counter()
    _generation(engine, worker.model_runner, 2)
    assert time.perf_counter() - start >= 3 * 0.002  # three engine steps, 2 ms each
    out = worker.tp_probe_collect()
    for t_e, t_l, t_x, t_z, _, _ in out["steps"][1:]:
        assert t_x - t_l == pytest.approx(3.0)  # 2 ms forward + 1 ms sleep inside the span
    slot = e.ctl.slot(1)
    assert slot["sleeps"] == 2 and e.ctl.slot(0)["delays"] == 3
    cal = worker.tp_probe_sleep_calibrate(500_000, 3)
    assert cal["median_ms"] == pytest.approx(0.5)


@pytest.mark.parametrize("rank, delayed", [(0, False), (3, True)])
def test_v064_worker_delay_only_on_ranks_above_zero(env, monkeypatch, rank, delayed):
    import time

    e, engine, worker = _v064(env, monkeypatch, rank=rank)
    e.ctl.set_knobs(worker_delay_ns=3_000_000)
    start = time.perf_counter()
    worker.model_runner.execute_model()
    took = time.perf_counter() - start
    assert (took >= 0.003) is delayed
    assert e.ctl.slot(1 + rank)["delays"] == int(delayed)
    assert e.ctl.slot(1 + rank)["rank"] == rank


def test_v064_profile_window(env, monkeypatch, tmp_path):
    e, engine, worker = _v064(env, monkeypatch)
    worker.tp_probe_profile_arm(2, 3, str(tmp_path))
    _generation(engine, worker.model_runner, 3)  # steps 0..3: window 2..4 does not end
    result = worker.tp_probe_profile_finish()
    assert "did not end" in result["error"]
    worker.tp_probe_profile_arm(1, 2, str(tmp_path))
    _generation(engine, worker.model_runner, 3)
    result = worker.tp_probe_profile_finish()
    assert result["steps"] == 2 and result["path"].endswith("rank0.pt.trace.json.gz")
    trace = json.loads(gzip.open(result["path"]).read())
    assert trace["kwargs"] == {"record_shapes": False, "profile_memory": False, "with_stack": False}
    assert not Path(result["path"][:-3]).exists() and e.ctl.slot(1)["profiled"] == 2  # both windows started
    assert worker.tp_probe_profile_finish()["error"] == "the profile window did not start"


def test_hook_errors_never_reach_vllm(env, monkeypatch):
    e, engine, worker = _v064(env, monkeypatch)

    def broken():
        raise RuntimeError("probe bug")

    monkeypatch.setattr(e.runtime._probe, "begin_step", broken)
    monkeypatch.setattr(e.runtime._probe, "engine_step", broken)
    # The hooks were bound at install, so break the bound copies through the module global.
    e.runtime._probe.control.set_knobs(spans_on=0)
    assert engine.step() == "stepped"
    assert worker.model_runner.execute_model() == ["output"]
    assert e.ctl.slot(0)["errors"] >= 1


def test_info_reports_device_backend_communicators_and_cache(env, monkeypatch):
    e, engine, worker = _v064(env, monkeypatch)
    worker.model_runner.execute_model()
    info = worker.tp_probe_info()
    assert info["cuda_uuid"] == "GPU-fake" and info["attention"] == ["FLASH_ATTN"]
    assert info["communicators"] == {"ca_comm": True, "pynccl_comm": False}
    assert info["kv_gpu_blocks"] == 100 and info["kv_block_size"] == 16


# --------------------------------------------------------------------------- vLLM 0.35.0


def test_v035_steps_span_execute_to_sample(env, monkeypatch):
    e = env(version="0.35.0")
    monkeypatch.setenv("TP_DECODE_PROBE_FILE", str(e.path))
    e.probe.register()
    core = e.mods["vllm.v1.engine.core"].EngineCore()
    worker = e.mods["vllm.v1.worker.gpu_worker"].Worker()
    assert core.step() == "stepped" and core.step_with_batch_queue() == "queued"
    worker.tp_probe_arm(10)
    e.ctl.set_knobs(spans_on=1)
    worker.execute_model(sched(16, prefill=True))  # piecewise prefill: three replays
    worker.sample_tokens()
    for _ in range(2):
        worker.execute_model(sched(1))
        worker.sample_tokens()
    worker.execute_model(sched(1))  # a step with no sampling call is closed by the next one
    worker.execute_model(sched(1))
    worker.sample_tokens()
    worker.execute_model(sched(0))  # empty batches with no sampling call are not steps
    worker.execute_model(sched(0))
    out = worker.tp_probe_collect()
    replays = [s[4] for s in out["steps"]]
    assert replays == [3, 1, 1, 1, 1]
    assert out["steps"][3][3] is None and out["steps"][4][3] is not None
    t_e, t_l, t_x, t_z, _, _ = out["steps"][1]
    assert t_x - t_l == pytest.approx(2.0) and t_z - t_x == pytest.approx(0.2)
    slots = e.ctl.slots()
    assert slots[1]["multi_replay"] == 1 and slots[1]["steps"] == 5 and slots[1]["spans"] == 5
    assert e.control.heartbeat_problems(slots, e.ctl.registry(), e.control.V035, 1) == []


def test_v035_generations_after_empty_batches_and_an_open_step(env, monkeypatch):
    # vLLM 0.35.0 ends each generation with empty batches that get no sampling call (engine core,
    # step_with_batch_queue). Every later generation must record cleanly.
    e = env(version="0.35.0")
    monkeypatch.setenv("TP_DECODE_PROBE_FILE", str(e.path))
    e.probe.register()
    worker = e.mods["vllm.v1.worker.gpu_worker"].Worker()
    worker.tp_probe_arm(10)
    e.ctl.set_knobs(spans_on=1)
    for _generation in range(3):
        worker.execute_model(sched(16, prefill=True))
        worker.sample_tokens()
        for _ in range(4):
            worker.execute_model(sched(1))
            worker.sample_tokens()
        worker.execute_model(sched(0))
        worker.execute_model(sched(0))
        out = worker.tp_probe_collect()
        assert [s[4] for s in out["steps"]] == [3, 1, 1, 1, 1] and all(s[3] is not None for s in out["steps"])
    worker.execute_model(sched(1))  # a step still open at collect comes back without Z
    out = worker.tp_probe_collect()
    assert len(out["steps"]) == 1 and out["steps"][0][3] is None
    worker.execute_model(sched(1))
    worker.sample_tokens()
    out = worker.tp_probe_collect()
    assert len(out["steps"]) == 1 and out["steps"][0][3] is not None
    slots = e.ctl.slots()
    assert slots[1]["errors"] == 0 and slots[1]["steps"] == 3 * 5 + 2 and slots[1]["spans"] == 3 * 5 + 2


# --------------------------------------------------------------------------- launch gate


def _logged_v064(env, monkeypatch, fail_replay=False):
    """A v064 probe whose events, GPU sleeps and graph replays write to the fake libcuda's log."""
    e = env()
    log = e.libcuda.log

    def record(self, _original=FakeEvent.record):
        log.append(("record",))
        _original(self)

    def gpu_sleep(cycles, _original=e.torch.cuda._sleep):
        log.append(("sleep",))
        _original(cycles)

    def replay(self):
        log.append(("replay", e.libcuda.word()))
        if fail_replay:
            raise RuntimeError("replay failed")
        Clock.gpu_ms += self.forward_ms

    monkeypatch.setattr(FakeEvent, "record", record)
    monkeypatch.setattr(e.torch.cuda, "_sleep", gpu_sleep)
    monkeypatch.setattr(FakeGraph, "replay", replay)  # before install, which wraps the class's replay
    monkeypatch.setenv("TP_DECODE_PROBE_FILE", str(e.path))
    e.probe.register()
    return e, e.mods["vllm.worker.worker"].Worker()


def test_launch_gate_holds_a_gpu_sleep_until_the_launch_returns(env, monkeypatch):
    e, worker = _logged_v064(env, monkeypatch)
    info = worker.tp_probe_info()
    assert info["launch_gate"] == {"ready": True, "error": None, "self_test_ms": pytest.approx(2.0)}
    worker.tp_probe_arm(10)
    e.libcuda.log.clear()
    e.ctl.set_knobs(spans_on=1)
    worker.model_runner.execute_model()  # spans with no sleep: E, L, the replay, X, Z and no wait
    assert e.libcuda.log == [("record",), ("record",), ("replay", 1), ("record",), ("record",)]
    e.libcuda.log.clear()
    e.ctl.set_knobs(spans_on=1, gpu_sleep_cycles=100_000)
    worker.model_runner.execute_model()
    # E, L, the wait (value 2: the self-test used 1), the sleep, the replay with the word still
    # below the wait's value, X, Z. The word is open after the step.
    assert e.libcuda.log == [("record",), ("record",), ("wait", 2), ("sleep",), ("replay", 1), ("record",),
                             ("record",)]
    assert e.libcuda.word() == 2
    e.ctl.set_knobs(spans_on=0, gpu_sleep_cycles=100_000)
    e.libcuda.log.clear()
    worker.model_runner.execute_model()  # a timed step with a GPU sleep waits too
    assert e.libcuda.log == [("wait", 3), ("sleep",), ("replay", 2)] and e.libcuda.word() == 3
    e.ctl.set_knobs(spans_on=0, gpu_sleep_cycles=0)
    e.libcuda.log.clear()
    worker.model_runner.execute_model()  # a timed step with no sleep: no wait and no events
    assert e.libcuda.log == [("replay", 3)]
    assert e.ctl.slot(1)["errors"] == 0


def test_launch_gate_opens_when_the_replay_raises(env, monkeypatch):
    e, worker = _logged_v064(env, monkeypatch, fail_replay=True)
    worker.tp_probe_arm(10)
    e.libcuda.log.clear()
    e.ctl.set_knobs(spans_on=1, gpu_sleep_cycles=100_000)
    with pytest.raises(RuntimeError, match="replay failed"):
        worker.model_runner.execute_model()
    # E, L, the wait (value 2: the self-test ran in arm), the sleep, the replay, Z
    assert e.libcuda.log == [("record",), ("record",), ("wait", 2), ("sleep",), ("replay", 1), ("record",)]
    assert e.libcuda.word() == 2 and e.runtime._probe.gate.open is None


def test_launch_gate_opens_when_the_hook_before_the_replay_raises(env, monkeypatch):
    # An exception that is not an Exception (Ctrl-C, SystemExit) after the wait must not leave it shut.
    e, worker = _logged_v064(env, monkeypatch)
    worker.tp_probe_info()

    def interrupted(cycles):
        raise KeyboardInterrupt

    monkeypatch.setattr(e.torch.cuda, "_sleep", interrupted)
    e.ctl.set_knobs(gpu_sleep_cycles=100_000)
    with pytest.raises(KeyboardInterrupt):
        worker.model_runner.execute_model()
    assert e.libcuda.log[-1] == ("wait", 2) and e.libcuda.word() == 2
    assert e.runtime._probe.gate.open is None


def test_launch_gate_waits_once_per_step_with_piecewise_replays(env, monkeypatch):
    e = env(version="0.35.0")
    monkeypatch.setenv("TP_DECODE_PROBE_FILE", str(e.path))
    e.probe.register()
    worker = e.mods["vllm.v1.worker.gpu_worker"].Worker()
    worker.tp_probe_arm(10)
    e.ctl.set_knobs(spans_on=1, gpu_sleep_cycles=100_000)
    worker.execute_model(sched(16, prefill=True))  # three replays and one wait (arm ran the self-test)
    worker.sample_tokens()
    worker.execute_model(sched(1))
    worker.sample_tokens()
    assert e.libcuda.log == [("wait", 1), ("wait", 2), ("wait", 3)] and e.libcuda.word() == 3
    assert e.ctl.slot(1)["errors"] == 0


@pytest.mark.parametrize("failure", ["no wait", "cuda error"])
def test_launch_gate_failures_are_counted(env, monkeypatch, failure):
    e = env()
    if failure == "no wait":
        e.libcuda.self_test_ms = 0.0  # the stream does not wait
    monkeypatch.setenv("TP_DECODE_PROBE_FILE", str(e.path))
    e.probe.register()
    worker = e.mods["vllm.worker.worker"].Worker()
    info = worker.tp_probe_info()
    if failure == "cuda error":
        assert info["launch_gate"]["ready"] is True
        e.libcuda.wait_error = 700
    else:
        assert info["launch_gate"]["ready"] is False and "did not wait" in info["launch_gate"]["error"]
    worker.tp_probe_arm(10)
    e.ctl.set_knobs(spans_on=1)
    worker.model_runner.execute_model()  # a step with no sleep does not use the gate
    assert e.ctl.slot(1)["errors"] == 0
    e.ctl.set_knobs(spans_on=1, gpu_sleep_cycles=100_000)
    assert worker.model_runner.execute_model() == ["output"]  # the step still runs
    slot = e.ctl.slot(1)
    assert slot["errors"] == 1 and slot["last_error"] == e.runtime.ERR_GATE and slot["sleeps"] == 1
    assert e.runtime._probe.gate.open is None


def _fake_graph_api(e, monkeypatch, runs=True):
    """torch.zeros, CUDAGraph and torch.cuda.graph for gate_check: a graph adds what it captured."""
    capture = []
    tensor = types.SimpleNamespace(value=0.0)
    current = {"device": 0}
    monkeypatch.setattr(e.torch.cuda, "set_device", lambda d: current.update(device=d))
    monkeypatch.setattr(e.torch.cuda, "Stream", lambda: types.SimpleNamespace(device=current["device"]), raising=False)

    def add_(v):
        if capture:
            capture[-1].append(v)
        else:
            tensor.value += v

    tensor.add_ = add_
    tensor.zero_ = lambda: setattr(tensor, "value", 0.0)
    tensor.item = lambda: tensor.value

    class Graph:
        def __init__(self):
            self.ops = []

        def replay(self):
            e.libcuda.log.append(("replay", e.libcuda.word()))
            if runs:
                tensor.value += sum(self.ops)

    class graph:  # noqa: N801 (torch's name)
        def __init__(self, g, stream=None):
            # torch's default capture stream is made once on the first device, so the check must pass its own.
            if stream is None or stream.device != current["device"]:
                raise RuntimeError("captured on another device's stream")
            self.g = g

        def __enter__(self):
            capture.append(self.g.ops)

        def __exit__(self, *exc):
            capture.pop()

    monkeypatch.setattr(e.torch, "zeros", lambda *a, **k: tensor, raising=False)
    monkeypatch.setattr(e.torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(e.torch.cuda, "graph", graph, raising=False)


@pytest.mark.parametrize("case", ["works", "no wait", "graph does not run"])
def test_gate_check_tests_every_gpu(env, monkeypatch, case):
    e = env()
    _fake_graph_api(e, monkeypatch, runs=case != "graph does not run")
    if case == "no wait":
        e.libcuda.self_test_ms = 0.0
    result = e.runtime.gate_check(e.torch)
    assert len(result["gpus"]) == 2
    if case == "works":
        assert result["ready"] is True and result["error"] is None
        for gpu in result["gpus"]:
            assert gpu["ready"] and gpu["self_test_ms"] == pytest.approx(2.0) and gpu["graph"]["kernels"] == 2000
        # Per GPU: the self-test's wait, then the graph's wait, replayed with the word below it.
        assert e.libcuda.log == [("wait", 1), ("wait", 2), ("replay", 1)] * 2
    elif case == "no wait":
        assert result["ready"] is False and "did not wait" in result["error"]
        assert ("replay", 1) not in e.libcuda.log
    else:
        assert result["ready"] is False and "left 0.0, expected 2000" in result["error"]


# --------------------------------------------------------------------------- heartbeat


def test_heartbeat_names_every_missing_part(env):
    e = env()
    c = e.control
    slots = {0: {"pid": 1, "version": c.V064, "steps": 3, "errors": 0, "last_error": 0},
             1: {"pid": 1, "version": c.V064, "steps": 3, "errors": 0, "last_error": 0},
             2: {"pid": 2, "version": c.V064, "steps": 0, "errors": 1, "last_error": 3}}
    problems = c.heartbeat_problems(slots, [(1, c.INSTALLED)], c.V064, 4)
    assert "rank 1: no steps counted" in problems
    assert any(p.startswith("rank 1: 1 probe errors") for p in problems)
    assert "rank 2: no process claimed its slot" in problems and "rank 3: no process claimed its slot" in problems
    slots[1]["pid"] = 9
    assert any("share one process" in p for p in c.heartbeat_problems(slots, [], c.V064, 2))
