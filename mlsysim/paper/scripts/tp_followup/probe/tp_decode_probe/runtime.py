"""What the probe does inside a vLLM process: patches, CUDA events, delays, profiles.

Loaded by ``tp_decode_probe.register`` only when ``TP_DECODE_PROBE_FILE`` names a
control file. Patches are class-level and installed once per process.

Per step (one call of the model runner's execute method) on each TP rank:

* E, at entry, then a busy-wait when a worker delay is set and this is rank >= 1;
* L, just before the first CUDA-graph replay, then ``torch.cuda._sleep`` when a GPU
  sleep is set;
* X, after each replay (the last one counts);
* Z, on rank 0 only, after sampling (vLLM 0.6.4: when the model runner returns;
  vLLM 0.35.0: when ``Worker.sample_tokens`` returns).

The probe also times the host inside the first graph launch call of a recorded step. On
vLLM 0.6.4 the stream is empty at L, so the GPU idles until that call has handed over the
graph, and X - L counts the wait.

In a step with a GPU sleep, the stream waits after L for the launch gate
(``LaunchGate``), which the host opens as soon as the replay call returns, and the
sleep follows the wait. So the whole sleep adds to the step.

On vLLM 0.35.0 the engine core also sends ``execute_model`` with an empty batch (no
scheduled tokens) near the end of a generation. Such a call runs no forward pass and
gets no sampling call, so it is not a step: nothing is counted or recorded for it.

Events are recorded only while the runner has spans switched on, into a ring that
``tp_probe_arm`` allocates and ``tp_probe_collect`` reads after each generation.
The engine step (``LLMEngine.step`` on 0.6.4, ``EngineCore.step`` and
``step_with_batch_queue`` on 0.35.0) counts its calls and busy-waits when a driver
delay is set. Every hook catches its own errors and counts them in the control file,
so the engine never sees one, and the runner refuses a configuration with errors.
"""

from __future__ import annotations

import functools
import gzip
import multiprocessing
import os
import shutil
import statistics
import time

from . import control as ctl

# Bits of the slot's "patched" field.
PATCH_STEP, PATCH_EXECUTE, PATCH_SAMPLE, PATCH_REPLAY, PATCH_METHODS = 1, 2, 4, 8, 16
# Error codes in the slot's "last_error" field.
ERR_BEGIN, ERR_END, ERR_REPLAY, ERR_STEP, ERR_SLEEP, ERR_GATE = 1, 2, 3, 4, 5, 6
# The gate's self-test keeps the stream waiting this long, and it must see at least half of it.
GATE_TEST_S = 0.002

_probe = None


def busy_wait(ns: int) -> None:
    end = time.perf_counter_ns() + ns
    while time.perf_counter_ns() < end:
        pass


# --------------------------------------------------------------------------- launch gate


class CudaDriver:
    """The CUDA driver calls the launch gate needs, through ctypes."""

    MEMHOSTALLOC_PORTABLE, MEMHOSTALLOC_DEVICEMAP = 0x01, 0x02
    STREAM_WAIT_VALUE_GEQ = 0x0

    def __init__(self):
        import ctypes

        self.ctypes = ctypes
        lib = ctypes.CDLL("libcuda.so.1")
        self._alloc = lib.cuMemHostAlloc
        self._alloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        self._device_pointer = lib.cuMemHostGetDevicePointer_v2
        self._device_pointer.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
        self._wait = lib.cuStreamWaitValue32_v2
        self._wait.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        for function in (self._alloc, self._device_pointer, self._wait):
            function.restype = ctypes.c_int

    @staticmethod
    def _check(code: int, name: str) -> None:
        if code != 0:
            raise RuntimeError(f"{name} returned CUDA error {code}")

    def host_word(self) -> tuple[int, int]:
        """A 32-bit word of pinned host memory set to 0: (host address, device address)."""
        ct = self.ctypes
        host = ct.c_void_p()
        self._check(self._alloc(ct.byref(host), 4, self.MEMHOSTALLOC_PORTABLE | self.MEMHOSTALLOC_DEVICEMAP),
                    "cuMemHostAlloc")
        ct.c_uint32.from_address(host.value).value = 0
        device = ct.c_uint64()
        self._check(self._device_pointer(ct.byref(device), host, 0), "cuMemHostGetDevicePointer")
        return host.value, device.value

    def wait_geq(self, stream: int, device: int, value: int) -> None:
        """Enqueue on ``stream``: wait until the word at ``device`` is at least ``value``."""
        self._check(self._wait(stream or None, device, value & 0xFFFFFFFF, self.STREAM_WAIT_VALUE_GEQ),
                    "cuStreamWaitValue32")

    def write(self, host: int, value: int) -> None:
        self.ctypes.c_uint32.from_address(host).value = value & 0xFFFFFFFF


def cuda_driver():
    return CudaDriver()


GATE_MARK = "LAUNCH_GATE "
GRAPH_TEST_KERNELS = 2000


def graph_behind_gate(torch, gate, kernels: int = GRAPH_TEST_KERNELS) -> dict:
    """Replay a CUDA graph of ``kernels`` small kernels behind a held wait, as a sleep step does.

    The replay call has to return while the stream waits, and the graph has to run once the
    word is written. A driver that blocks the launch behind the wait hangs here, in the
    runner's check with its time limit, before any engine.
    """
    x = torch.zeros(1, device="cuda")
    x.add_(1)  # loads the kernel before the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    # torch.cuda.graph's default capture stream is made once, on the first device it meets, so a
    # check of the next GPU would capture and replay on the first. Each GPU gets its own stream.
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        for _ in range(kernels):
            x.add_(1)
    x.zero_()
    torch.cuda.synchronize()
    gate.wait()
    start = time.perf_counter()
    try:
        graph.replay()
    finally:
        launch_ms = 1000 * (time.perf_counter() - start)
        gate.release()
    torch.cuda.synchronize()
    value = x.item()
    if value != kernels:
        raise RuntimeError(f"the graph behind the wait left {value}, expected {kernels}")
    return {"kernels": kernels, "launch_ms": launch_ms}


def gate_check(torch) -> dict:
    """The gate's self-test and a graph replay behind it on every visible GPU, before any engine."""
    results = []
    for index in range(torch.cuda.device_count()):
        torch.cuda.set_device(index)
        torch.cuda.synchronize()  # the first runtime call makes the device's context current
        gate = LaunchGate(torch)
        gate.ready()
        state = gate.state()
        if state["ready"]:
            try:
                state["graph"] = graph_behind_gate(torch, gate)
            except Exception as error:
                state.update(ready=False, error=f"graph behind the wait: {error!r}")
        results.append(state)
    failed = [r["error"] for r in results if not r["ready"]]
    error = failed[0] if failed else None if results else "no GPU is visible"
    return {"ready": error is None, "error": error, "gpus": results}


class LaunchGate:
    """Holds a GPU sleep until the CUDA-graph replay call has returned.

    L1 (2026-12-12) found that on vLLM 0.6.4 the stream is empty when L is recorded, so the
    GPU waits while the host is inside ``CUDAGraph.replay``, and a GPU sleep enqueued at L
    ran during that wait (about 0.2 ms of the 1 ms sleep). In a step with a sleep the
    stream now waits after L on a word of pinned host memory, and the host writes the word
    as soon as the replay call returns.
    """

    def __init__(self, torch):
        self.torch = torch
        self.driver = None
        self.host = None
        self.device = None
        self.seq = 0
        self.open = None  # the value of a wait that is enqueued and not yet released
        self.error: str | None = None
        self.test_ms: float | None = None

    def ready(self) -> bool:
        """Set up once per process and test that the stream really waits. False if the gate cannot work."""
        if self.device is not None:
            return True
        if self.error is not None:
            return False
        try:
            self.torch.cuda.synchronize()  # makes the device's context current for the driver calls
            self.driver = cuda_driver()
            self.host, self.device = self.driver.host_word()
            self.test_ms = self._self_test()
            if self.test_ms < 500 * GATE_TEST_S:
                raise RuntimeError(f"the stream did not wait: {self.test_ms:.3f} ms for a "
                                   f"{1000 * GATE_TEST_S:.1f} ms wait")
        except Exception as error:
            self.error = repr(error)
            self.device = None
            return False
        return True

    def _self_test(self) -> float:
        torch = self.torch
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        self.wait()
        try:
            end.record()
            time.sleep(GATE_TEST_S)
        finally:
            self.release()
        end.synchronize()
        return start.elapsed_time(end)

    def wait(self) -> None:
        self.seq += 1
        self.driver.wait_geq(int(self.torch.cuda.current_stream().cuda_stream), self.device, self.seq)
        self.open = self.seq

    def release(self) -> None:
        if self.open is not None:
            value, self.open = self.open, None
            self.driver.write(self.host, value)

    def state(self) -> dict:
        return {"ready": self.device is not None, "error": self.error, "self_test_ms": self.test_ms}


class Probe:
    """Per-process state. ``torch`` is passed in so tests can use a fake."""

    def __init__(self, control: ctl.Control, version: int, torch):
        self.control = control
        self.version = version
        self.torch = torch
        self.pid = os.getpid()
        self.rank: int | None = None
        self.slot: int | None = None
        self.patched = 0
        # step state
        self.in_step = False
        self.step_spans = False
        self.step_sleep = 0
        self.step_replays = 0
        self.step_index = -1
        self.launch_start: int | None = None  # host clock when the graph launch call began
        self.gate = LaunchGate(torch)
        # ring
        self.events: list = []
        self.capacity = 0
        self.records: list[list] = []
        # profile window: [first local step, steps, output path], counted in local steps
        self.local_steps = 0
        self.profile_plan: list | None = None
        self.profiler = None
        self.profile_error: str | None = None

    # identity ---------------------------------------------------------------

    def _claim_worker(self) -> None:
        if self.slot is not None:
            return
        self.rank = tp_rank()
        self.slot = ctl.worker_slot(self.rank)
        c = self.control
        c.put(self.slot, "pid", self.pid)
        c.put(self.slot, "role", ctl.WORKER)
        c.put(self.slot, "rank", self.rank)
        c.put(self.slot, "version", self.version)
        c.put(self.slot, "patched", self.patched)

    def _fail(self, slot: int | None, code: int) -> None:
        try:
            target = 0 if slot is None else slot
            self.control.add(target, "errors")
            self.control.put(target, "last_error", code)
        except Exception:
            pass

    # engine step (scheduler) ------------------------------------------------

    def engine_step(self) -> None:
        c = self.control
        if c.get(0, "pid") != self.pid:
            c.put(0, "pid", self.pid)
            c.put(0, "role", ctl.SCHEDULER)
            c.put(0, "rank", -1)
            c.put(0, "version", self.version)
            c.put(0, "patched", self.patched)
        c.add(0, "steps")
        delay = c.knobs()[1]
        if delay > 0:
            busy_wait(delay)
            c.add(0, "delays")

    # model step -------------------------------------------------------------

    def begin_worker_step(self, *args, **kwargs) -> None:
        """vLLM 0.35.0's ``Worker.execute_model(scheduler_output)``: a step unless the batch is empty."""
        output = args[0] if args else kwargs.get("scheduler_output")
        if getattr(output, "total_num_scheduled_tokens", 1) == 0:
            return
        self.begin_step()

    def begin_step(self) -> None:
        if self.in_step:  # a step that never reached its end (no sampling call): close it without Z
            self._close_step(with_z=False)
        self._claim_worker()
        c, slot = self.control, self.slot
        spans_on, _, worker_ns, sleep_cycles, _, _, _, _ = c.knobs()
        c.add(slot, "steps")
        self.local_steps += 1
        self._maybe_start_profile()
        self.in_step = True
        self.step_spans = bool(spans_on) and self.capacity > 0
        self.step_sleep = sleep_cycles
        self.step_replays = 0
        self.step_index = -1
        if self.step_spans:
            if len(self.records) < self.capacity:
                self.step_index = len(self.records)
                self.events[4 * self.step_index].record()
                self.records.append([True, False, False, False, 0, None])
            else:
                c.add(slot, "overflow")
        if worker_ns > 0 and self.rank >= 1:
            busy_wait(worker_ns)
            c.add(slot, "delays")

    def before_replay(self) -> None:
        if not self.in_step:
            return
        if self.step_replays == 0:
            if self.step_index >= 0:
                self.events[4 * self.step_index + 1].record()
                self.records[self.step_index][1] = True
            if self.step_sleep > 0:
                try:
                    if not self.gate.ready():
                        raise RuntimeError(self.gate.error)
                    self.gate.wait()
                except Exception:
                    self._fail(self.slot, ERR_GATE)
                try:
                    self.torch.cuda._sleep(int(self.step_sleep))
                    self.control.add(self.slot, "sleeps")
                except Exception:
                    self._fail(self.slot, ERR_SLEEP)
            self.launch_start = time.perf_counter_ns()

    def after_replay(self) -> None:
        launch_end = time.perf_counter_ns()
        if not self.in_step:
            return
        if self.step_replays == 0 and self.step_index >= 0 and self.launch_start is not None:
            self.records[self.step_index][5] = (launch_end - self.launch_start) / 1e6
        self.launch_start = None
        self.step_replays += 1
        self.control.add(self.slot, "replays")
        if self.step_index >= 0:
            self.events[4 * self.step_index + 2].record()
            self.records[self.step_index][2] = True

    def end_step(self) -> None:
        if self.in_step:
            self._close_step(with_z=True)

    def _close_step(self, with_z: bool) -> None:
        self.gate.release()  # every replay opens it already, so this is a safety net
        c, slot = self.control, self.slot
        if 0 <= self.step_index < len(self.records):
            record = self.records[self.step_index]
            if with_z and self.rank == 0:
                self.events[4 * self.step_index + 3].record()
                record[3] = True
            record[4] = self.step_replays
            c.add(slot, "spans")
            if self.step_replays > 1:
                c.add(slot, "multi_replay")
        self.in_step = False
        self.step_index = -1
        self._maybe_stop_profile()

    # ring -------------------------------------------------------------------

    def arm(self, capacity: int) -> int:
        """Allocate 4 events per step for ``capacity`` steps and create them all now, off the measured path."""
        torch = self.torch
        if capacity > self.capacity:
            self.events += [torch.cuda.Event(enable_timing=True) for _ in range(4 * (capacity - self.capacity))]
            self.capacity = capacity
        for event in self.events:
            event.record()  # torch creates the CUDA event on its first record
        torch.cuda.synchronize()
        self.records = []
        self.in_step, self.step_index = False, -1
        self.gate.ready()  # set up off the measured path, before any sleep step records spans
        return self.capacity

    def collect(self) -> dict:
        """Times of E, L, X, Z per recorded step, in ms from the first step's E, with the step's replay
        count and the host time inside its first graph launch call (ms); then clear the ring."""
        self._claim_worker()
        if self.in_step:  # a step with no end: kept without Z, so the runner sees it
            self._close_step(with_z=False)
        self.torch.cuda.synchronize()
        steps = []
        if self.records:
            ref = self.events[0]
            for i, record in enumerate(self.records):
                times = [ref.elapsed_time(self.events[4 * i + j]) if record[j] else None for j in range(4)]
                steps.append(times + [record[4], record[5]])
        self.records = []
        return {"rank": self.rank, "pid": self.pid, "version": self.version, "steps": steps}

    # GPU sleep calibration ----------------------------------------------------

    def sleep_calibrate(self, cycles: int, repeats: int) -> dict:
        torch = self.torch
        self._claim_worker()
        self.gate.ready()  # set up off the measured path, before the sleep configuration's steps
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        values = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            start.record()
            torch.cuda._sleep(int(cycles))
            end.record()
            end.synchronize()
            values.append(start.elapsed_time(end))
        return {"rank": self.rank, "cycles": int(cycles), "ms": values, "median_ms": statistics.median(values)}

    # profile window -----------------------------------------------------------

    def profile_arm(self, start_step: int, steps: int, path: str) -> dict:
        """Profile local steps start_step .. start_step + steps - 1 of what follows (0 is the next step)."""
        self._claim_worker()
        self.profile_plan = [self.local_steps + 1 + start_step, steps, path]
        self.profiler, self.profile_error = None, None
        return {"rank": self.rank, "first_local_step": self.profile_plan[0]}

    def _maybe_start_profile(self) -> None:
        plan = self.profile_plan
        if plan is None or self.profiler is not None or self.local_steps != plan[0]:
            return
        try:
            profiler = self.torch.profiler
            self.profiler = profiler.profile(activities=[profiler.ProfilerActivity.CUDA], record_shapes=False,
                                             profile_memory=False, with_stack=False)
            self.profiler.start()
            self.control.add(self.slot, "profiled")
        except Exception as error:
            self.profile_error = repr(error)
            self.profile_plan = None
            self.profiler = None

    def _maybe_stop_profile(self) -> None:
        plan = self.profile_plan
        if plan is None or self.profiler is None or self.local_steps != plan[0] + plan[1] - 1:
            return
        try:
            self.profiler.stop()
        except Exception as error:
            self.profile_error = repr(error)
        self.profile_plan = plan + ["stopped"]

    def profile_finish(self) -> dict:
        """Write the stopped window's trace as gzip JSON; report what happened."""
        self._claim_worker()
        plan, profiler = self.profile_plan, self.profiler
        self.profile_plan, self.profiler = None, None
        if self.profile_error is not None:
            return {"rank": self.rank, "error": self.profile_error}
        if plan is None or profiler is None:
            return {"rank": self.rank, "error": "the profile window did not start"}
        if len(plan) < 4:
            try:
                profiler.stop()
            except Exception:
                pass
            return {"rank": self.rank, "error": "the profile window did not end inside the generation"}
        target = f"{plan[2]}/rank{self.rank}.pt.trace.json"
        try:
            profiler.export_chrome_trace(target)
            with open(target, "rb") as src, gzip.open(target + ".gz", "wb") as dst:
                shutil.copyfileobj(src, dst)
            os.remove(target)
        except Exception as error:
            return {"rank": self.rank, "error": repr(error)}
        return {"rank": self.rank, "path": target + ".gz", "first_local_step": plan[0], "steps": plan[1]}


# --------------------------------------------------------------------------- vLLM glue


def tp_rank() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return int(get_tensor_model_parallel_rank())
    except Exception:
        return 0


def engine_info(worker) -> dict:
    """What a worker can say about its engine: device, attention implementation, communicators, KV cache."""
    torch = _probe.torch
    info = {"rank": _probe.rank if _probe.rank is not None else tp_rank(), "pid": os.getpid()}
    try:
        device = torch.cuda.current_device()
        info["cuda_uuid"] = str(torch.cuda.get_device_properties(device).uuid)
    except Exception as error:
        info["cuda_uuid_error"] = repr(error)
    backends = set()
    try:
        model = worker.model_runner.model
        for module in model.modules():
            for attr in ("impl", "attn_backend"):
                value = getattr(module, attr, None)
                if value is None:
                    continue
                name = getattr(value, "get_name", None)
                try:
                    backends.add(name() if callable(name) else type(value).__name__)
                except Exception:
                    backends.add(type(value).__name__)
    except Exception as error:
        info["attention_error"] = repr(error)
    info["attention"] = sorted(backends)
    comms = {}
    try:
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        for holder in (group, getattr(group, "device_communicator", None)):
            if holder is None:
                continue
            for name in dir(holder):
                if name.endswith("_comm") and not name.startswith("__"):
                    value = getattr(holder, name, None)
                    comms[name] = bool(value is not None and not getattr(value, "disabled", False))
    except Exception as error:
        info["communicator_error"] = repr(error)
    info["communicators"] = comms
    cache = getattr(worker, "cache_config", None)
    info["kv_gpu_blocks"] = getattr(cache, "num_gpu_blocks", None)
    info["kv_block_size"] = getattr(cache, "block_size", None)
    _probe.gate.ready()
    info["launch_gate"] = _probe.gate.state()
    return info


def _hook(method, before=None, after=None, code_before=ERR_BEGIN, code_after=ERR_END, before_args=False):
    """Wrap an unbound method; hooks never raise into vLLM and the method runs exactly once.

    With ``before_args`` the before hook gets the method's arguments.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if before is not None:
            try:
                if before_args:
                    before(*args, **kwargs)
                else:
                    before()
            except Exception:
                _probe._fail(_probe.slot, code_before)
        try:
            return method(self, *args, **kwargs)
        finally:
            if after is not None:
                try:
                    after()
                except Exception:
                    _probe._fail(_probe.slot, code_after)

    wrapper.__tp_decode_probe__ = True
    return wrapper


def _engine_step_hook(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            _probe.engine_step()
        except Exception:
            _probe._fail(0, ERR_STEP)
        return method(self, *args, **kwargs)

    wrapper.__tp_decode_probe__ = True
    return wrapper


def _replay_hook(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            try:
                _probe.before_replay()
            except Exception:
                _probe._fail(_probe.slot, ERR_REPLAY)
            result = method(self, *args, **kwargs)
        finally:
            # Open the launch gate as soon as the launch call returns, also when it or the hook
            # before it raised: a wait left enqueued would stop the stream for good.
            try:
                _probe.gate.release()
            except Exception:
                _probe._fail(_probe.slot, ERR_GATE)
        try:
            _probe.after_replay()
        except Exception:
            _probe._fail(_probe.slot, ERR_REPLAY)
        return result

    wrapper.__tp_decode_probe__ = True
    return wrapper


def _patch(owner, name: str, make) -> bool:
    current = getattr(owner, name)
    if getattr(current, "__tp_decode_probe__", False):
        return False
    setattr(owner, name, make(current))
    return True


WORKER_METHODS = {
    "tp_probe_arm": lambda self, capacity: _probe.arm(int(capacity)),
    "tp_probe_collect": lambda self: _probe.collect(),
    "tp_probe_sleep_calibrate": lambda self, cycles, repeats: _probe.sleep_calibrate(int(cycles), int(repeats)),
    "tp_probe_profile_arm": lambda self, start, steps, path: _probe.profile_arm(int(start), int(steps), str(path)),
    "tp_probe_profile_finish": lambda self: _probe.profile_finish(),
    "tp_probe_info": lambda self: engine_info(self),
}


def install(path: str) -> int:
    """Install the patches for this process's vLLM version; return the registry status."""
    global _probe
    control = ctl.Control(path)
    if _probe is not None:
        control.register(os.getpid(), ctl.INSTALLED)
        return ctl.INSTALLED
    import torch
    import vllm

    version = str(getattr(vllm, "__version__", ""))
    if version.startswith("0.6.4"):
        tag = ctl.V064
    elif version.startswith("0.35."):
        tag = ctl.V035
    else:
        control.register(os.getpid(), ctl.UNKNOWN_VERSION)
        return ctl.UNKNOWN_VERSION
    if tag == ctl.V035 and multiprocessing.parent_process() is None:
        # vLLM 0.35.0's front end runs no engine step and no model; the engine core and the
        # workers are processes it starts. Patching nothing here keeps the front end as shipped.
        control.register(os.getpid(), ctl.INSTALLED)
        return ctl.INSTALLED
    _probe = Probe(control, tag, torch)
    graph_class = torch.cuda.CUDAGraph
    if _patch(graph_class, "replay", _replay_hook):
        _probe.patched |= PATCH_REPLAY
    if tag == ctl.V064:
        from vllm.engine.llm_engine import LLMEngine
        from vllm.worker.model_runner import ModelRunner
        from vllm.worker.worker import Worker

        if _patch(LLMEngine, "step", _engine_step_hook):
            _probe.patched |= PATCH_STEP
        if _patch(ModelRunner, "execute_model",
                  lambda m: _hook(m, before=_probe.begin_step, after=_probe.end_step)):
            _probe.patched |= PATCH_EXECUTE | PATCH_SAMPLE
    else:
        from vllm.v1.engine.core import EngineCore
        from vllm.v1.worker.gpu_worker import Worker

        patched_step = _patch(EngineCore, "step", _engine_step_hook)
        patched_queue = _patch(EngineCore, "step_with_batch_queue", _engine_step_hook)
        if patched_step and patched_queue:
            _probe.patched |= PATCH_STEP
        if _patch(Worker, "execute_model", lambda m: _hook(m, before=_probe.begin_worker_step, before_args=True)):
            _probe.patched |= PATCH_EXECUTE
        if _patch(Worker, "sample_tokens", lambda m: _hook(m, after=_probe.end_step)):
            _probe.patched |= PATCH_SAMPLE
    for name, function in WORKER_METHODS.items():
        setattr(Worker, name, function)
    _probe.patched |= PATCH_METHODS
    control.register(os.getpid(), ctl.INSTALLED)
    return ctl.INSTALLED
