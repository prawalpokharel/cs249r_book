"""Fake torch, vLLM and NVML modules for the follow-up TP decode test's tests.

The fakes follow the call paths the probe patches and the harness calls. A fake GPU
clock moves only when a fake kernel runs, so CUDA-event times are exact. ``FakeLLM``
is a one-rank engine: each generation is one prefill step and then one decode step
per output token, the last of them the extra step vLLM 0.6.4's asynchronous output
processing runs.
"""

from __future__ import annotations

import json
import os
import types
from pathlib import Path


class Clock:
    gpu_ms = 0.0
    forward_ms = 2.0
    tail_ms = 0.2
    pre_ms = 0.05


class FakeEvent:
    def __init__(self, enable_timing=False):
        self.t = None

    def record(self):
        self.t = Clock.gpu_ms

    def elapsed_time(self, end):
        return end.t - self.t

    def synchronize(self):
        pass


class FakeGraph:
    def replay(self):
        Clock.gpu_ms += Clock.forward_ms


class FakeProfile:
    """Writes a trace with one graph launch per profiled step and outside kernels between them."""

    def __init__(self, activities=None, **kwargs):
        self.kwargs = kwargs
        self.start_ms = None
        self.stop_ms = None

    def start(self):
        self.start_ms = Clock.gpu_ms

    def stop(self):
        self.stop_ms = Clock.gpu_ms

    def export_chrome_trace(self, path):
        Path(path).write_text(json.dumps({"traceEvents": trace_events(self.start_ms, self.stop_ms)}))


def trace_events(start_ms: float, stop_ms: float) -> list[dict]:
    """A synthetic trace of the decode steps between two clock readings (µs, like kineto)."""
    events = []
    period = Clock.pre_ms + Clock.forward_ms + Clock.tail_ms
    t = start_ms + Clock.pre_ms
    corr = 1
    while t + Clock.forward_ms <= stop_ms + 1e-9:
        us = t * 1000.0
        events.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaGraphLaunch", "ts": us - 5, "dur": 4,
                       "args": {"correlation": corr}})
        half = Clock.forward_ms * 500.0
        events.append({"ph": "X", "cat": "kernel", "name": "gemv_kernel", "ts": us, "dur": half,
                       "args": {"correlation": corr}})
        events.append({"ph": "X", "cat": "kernel", "name": "flash_fwd", "ts": us + half, "dur": half,
                       "args": {"correlation": corr}})
        end = us + 2 * half
        events.append({"ph": "X", "cat": "kernel", "name": "lm_head_gemm", "ts": end + 10,
                       "dur": Clock.tail_ms * 1000.0 - 60, "args": {"correlation": 10_000 + corr}})
        events.append({"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pageable)",
                       "ts": end + Clock.tail_ms * 1000.0 - 40, "dur": 20, "args": {"correlation": 20_000 + corr}})
        events.append({"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)",
                       "ts": end + Clock.tail_ms * 1000.0 + 10, "dur": 30, "args": {"correlation": 30_000 + corr}})
        t += period
        corr += 1
    return events


def fake_torch():
    torch = types.ModuleType("torch")
    torch.__version__ = "2.5.1+fake"
    torch.version = types.SimpleNamespace(cuda="12.4")
    cuda = types.ModuleType("torch.cuda")
    cuda.Event = FakeEvent
    cuda.CUDAGraph = type("CUDAGraph", (FakeGraph,), {})
    cuda.synchronize = lambda: None

    def _sleep(cycles):
        Clock.gpu_ms += cycles / 1e6  # 1 ms per million cycles

    cuda._sleep = _sleep
    cuda.current_device = lambda: 0
    cuda.current_stream = lambda: types.SimpleNamespace(cuda_stream=0)

    def get_device_properties(device):
        """Like CUDA, device numbers count only the GPUs CUDA_VISIBLE_DEVICES leaves visible."""
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
        return types.SimpleNamespace(uuid=f"0000-fake-{visible[device]}")

    cuda.get_device_properties = get_device_properties
    profiler = types.ModuleType("torch.profiler")
    profiler.profile = FakeProfile
    profiler.ProfilerActivity = types.SimpleNamespace(CUDA="CUDA", CPU="CPU")
    torch.cuda, torch.profiler = cuda, profiler
    return torch


class FakeLibcuda:
    """The three libcuda calls of the probe's launch gate, on real host memory.

    The fake GPU runs ahead of the host, so a wait on the host word costs no fake GPU time,
    except a gate's first wait (value 1), its self-test: there the stream waits
    ``self_test_ms``. ``log`` lists the waits; ``wait_error`` makes the wait call fail.
    """

    def __init__(self, clock, self_test_ms: float = 2.0):
        import ctypes

        self.ctypes = ctypes
        self.clock = clock
        self.self_test_ms = self_test_ms
        self.buffers = []
        self.log: list[tuple] = []
        self.wait_error = 0
        # Plain functions, so the driver wrapper can set argtypes and restype on them.
        self.cuMemHostAlloc = lambda *args: self._alloc(*args)
        self.cuMemHostGetDevicePointer_v2 = lambda *args: self._device_pointer(*args)
        self.cuStreamWaitValue32_v2 = lambda *args: self._wait(*args)

    def _alloc(self, pointer, size, flags):
        buffer = self.ctypes.create_string_buffer(size)
        self.buffers.append(buffer)
        pointer._obj.value = self.ctypes.addressof(buffer)
        return 0

    def _device_pointer(self, pointer, host, flags):
        pointer._obj.value = host.value
        return 0

    def _wait(self, stream, device, value, flags):
        if self.wait_error:
            return self.wait_error
        self.log.append(("wait", value))
        if value == 1:
            self.clock.gpu_ms += self.self_test_ms
        return 0

    def word(self) -> int:
        """The newest gate's host word."""
        return self.ctypes.c_uint32.from_address(self.ctypes.addressof(self.buffers[-1])).value

    def install(self, monkeypatch) -> None:
        real = self.ctypes.CDLL
        monkeypatch.setattr(self.ctypes, "CDLL",
                            lambda name, *a, **k: self if name == "libcuda.so.1" else real(name, *a, **k))


def module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


class SamplingParams:
    def __init__(self, max_tokens=16, temperature=1.0, ignore_eos=False, detokenize=True):
        self.max_tokens = max_tokens
        self.temperature, self.ignore_eos, self.detokenize = temperature, ignore_eos, detokenize


def fake_vllm_064(torch, register, record: dict):
    """vLLM 0.6.4.post1 with one rank. ``register`` is the plugin's entry point, called as vLLM would."""

    class LLMEngine:
        def step(self):
            return []

    class ModelRunner:
        def __init__(self):
            self.graph = torch.cuda.CUDAGraph()
            self.model = types.SimpleNamespace(modules=lambda: [
                types.SimpleNamespace(impl=types.SimpleNamespace(get_name=lambda: "FLASH_ATTN"))])

        def execute_model(self, decode=True):
            Clock.gpu_ms += Clock.pre_ms
            if decode:
                self.graph.replay()
            else:
                Clock.gpu_ms += 5.0
            Clock.gpu_ms += Clock.tail_ms
            return ["output"]

    class Worker:
        def __init__(self):
            self.model_runner = ModelRunner()
            self.cache_config = types.SimpleNamespace(num_gpu_blocks=4096, block_size=16)

    class LLM:
        def __init__(self, model, revision, tokenizer_revision, dtype, seed, tensor_parallel_size, **settings):
            record["settings"] = settings
            if "swap_space" not in settings:
                raise TypeError("vLLM 0.6.4 test: swap_space was expected")
            register()
            self.engine = LLMEngine()
            self.worker = Worker()
            self.llm_engine = types.SimpleNamespace(
                cache_config=self.worker.cache_config, model_executor=types.SimpleNamespace(driver_worker=self.worker),
                scheduler=[types.SimpleNamespace(num_cumulative_preemption=0)])

        def get_tokenizer(self):
            return types.SimpleNamespace(vocab_size=1000)

        def generate(self, prompts, params, use_tqdm=False):
            self.engine.step()
            self.worker.model_runner.execute_model(decode=False)
            for _ in range(params.max_tokens):  # max_tokens - 1 decode steps and the extra one
                self.engine.step()
                self.worker.model_runner.execute_model(decode=True)
            n = params.max_tokens
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[1] * n)],
                                          metrics=types.SimpleNamespace(first_token_time=0.0,
                                                                        finished_time=0.002 * (n - 1)))
                    for _ in prompts]

    vllm = module("vllm", __version__="0.6.4.post1", LLM=LLM, SamplingParams=SamplingParams)
    return {
        "vllm": vllm,
        "vllm.distributed": module("vllm.distributed", get_tensor_model_parallel_rank=lambda: 0),
        "vllm.distributed.parallel_state": module(
            "vllm.distributed.parallel_state",
            get_tp_group=lambda: types.SimpleNamespace(ca_comm=None, pynccl_comm=None)),
        "vllm.engine": module("vllm.engine"),
        "vllm.engine.llm_engine": module("vllm.engine.llm_engine", LLMEngine=LLMEngine),
        "vllm.worker": module("vllm.worker"),
        "vllm.worker.model_runner": module("vllm.worker.model_runner", ModelRunner=ModelRunner),
        "vllm.worker.worker": module("vllm.worker.worker", Worker=Worker),
    }


class NVMLError(Exception):
    pass


def fake_pynvml(count: int = 8, name: str = "NVIDIA H100 80GB HBM3"):
    """NVML with ``count`` boards whose energy counters rise 300 W per board."""
    import time

    start = time.perf_counter()
    n = module("pynvml", NVMLError=NVMLError, NVML_CLOCK_SM=0, NVML_CLOCK_MEM=1, NVML_TEMPERATURE_GPU=0)
    n.nvmlInit = lambda: None
    n.nvmlShutdown = lambda: None
    n.nvmlDeviceGetCount = lambda: count
    n.nvmlDeviceGetHandleByIndex = lambda i: i
    n.nvmlDeviceGetTotalEnergyConsumption = lambda h: int((time.perf_counter() - start) * 300_000) + 1_000_000
    n.nvmlDeviceGetPowerUsage = lambda h: 300_000
    n.nvmlDeviceGetName = lambda h: name
    n.nvmlDeviceGetUUID = lambda h: f"GPU-0000-fake-{h}"
    n.nvmlDeviceGetPciInfo = lambda h: types.SimpleNamespace(busId=f"0000:{h:02x}:00.0")
    n.nvmlSystemGetDriverVersion = lambda: "595.112.13"
    n.nvmlSystemGetCudaDriverVersion = lambda: 13020
    n.nvmlDeviceGetMemoryInfo = lambda h: types.SimpleNamespace(total=80 * 2**30, used=0)
    n.nvmlDeviceGetPowerManagementLimit = lambda h: 700_000
    n.nvmlDeviceGetEnforcedPowerLimit = lambda h: 700_000
    n.nvmlDeviceGetMaxClockInfo = lambda h, c: 1980
    n.nvmlDeviceGetPersistenceMode = lambda h: 1
    n.nvmlDeviceGetClockInfo = lambda h, c: 1980
    n.nvmlDeviceGetTemperature = lambda h, t: 40
    n.nvmlDeviceGetCurrentClocksEventReasons = lambda h: 0
    return n


EMPTY_STEPS = 2  # empty batches vLLM 0.35.0 schedules at the end of a generation, as its requests finish


def scheduled(tokens: int, prefill: bool = False):
    """A stand-in for vLLM 0.35.0's SchedulerOutput. ``prefill`` is the fake's own flag for piecewise replays."""
    return types.SimpleNamespace(total_num_scheduled_tokens=tokens, prefill=prefill)


def fake_vllm_035(torch, register, record: dict, gpu_blocks: int = 4096):
    """vLLM 0.35.0 with one rank in the engine-core process (UniProcExecutor). The front end
    reaches the worker only through ``collective_rpc``. A generation is one prefill step
    (piecewise graphs, three replays) and then one decode step per further token."""

    class EngineCore:
        def step(self):
            return []

        def step_with_batch_queue(self):
            return []

    class Runner:
        def __init__(self):
            self.graph = torch.cuda.CUDAGraph()
            self.model = types.SimpleNamespace(modules=lambda: [
                types.SimpleNamespace(impl=types.SimpleNamespace(get_name=lambda: "FLASH_ATTN"))])

    class Worker:
        def __init__(self):
            self.model_runner = Runner()

        def execute_model(self, scheduler_output):
            if scheduler_output.total_num_scheduled_tokens == 0:
                return None  # vLLM 0.35.0's model runner returns before any forward
            Clock.gpu_ms += Clock.pre_ms
            for _ in range(3 if scheduler_output.prefill else 1):
                self.model_runner.graph.replay()
            return None

        def sample_tokens(self, grammar=None):
            Clock.gpu_ms += Clock.tail_ms
            return "sampled"

    class LLM:
        def __init__(self, model, revision, tokenizer_revision, dtype, seed, tensor_parallel_size, **settings):
            record["settings"] = settings
            if "swap_space" in settings:
                raise TypeError("vLLM 0.35 test: swap_space is not an engine argument")
            register()  # as the engine-core process loads general plugins
            self.core = EngineCore()
            self.worker = Worker()
            cache = types.SimpleNamespace(num_gpu_blocks=gpu_blocks, block_size=16)
            config = types.SimpleNamespace(
                cache_config=cache, scheduler_config=types.SimpleNamespace(async_scheduling=True),
                compilation_config=types.SimpleNamespace(cudagraph_mode="FULL_AND_PIECEWISE"),
                attention_config=types.SimpleNamespace(backend=None))
            self.llm_engine = types.SimpleNamespace(vllm_config=config)

        def get_tokenizer(self):
            return types.SimpleNamespace(vocab_size=1000)

        def collective_rpc(self, method, args=()):
            return [getattr(self.worker, method)(*args)]

        def generate(self, prompts, params, use_tqdm=False):
            self.core.step()
            self.worker.execute_model(scheduled(16 * len(prompts), prefill=True))
            self.worker.sample_tokens()
            for _ in range(params.max_tokens - 1):
                self.core.step()
                self.worker.execute_model(scheduled(len(prompts)))
                self.worker.sample_tokens()
            for _ in range(EMPTY_STEPS):  # sent with no sampling call
                self.core.step()
                self.worker.execute_model(scheduled(0))
            n = params.max_tokens
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[1] * n)]) for _ in prompts]

    vllm = module("vllm", __version__="0.35.0", LLM=LLM, SamplingParams=SamplingParams)
    return {
        "vllm": vllm,
        "vllm.distributed": module("vllm.distributed", get_tensor_model_parallel_rank=lambda: 0),
        "vllm.distributed.parallel_state": module(
            "vllm.distributed.parallel_state",
            get_tp_group=lambda: types.SimpleNamespace(device_communicator=types.SimpleNamespace(ca_comm=None))),
        "vllm.v1": module("vllm.v1"),
        "vllm.v1.engine": module("vllm.v1.engine"),
        "vllm.v1.engine.core": module("vllm.v1.engine.core", EngineCore=EngineCore),
        "vllm.v1.worker": module("vllm.v1.worker"),
        "vllm.v1.worker.gpu_worker": module("vllm.v1.worker.gpu_worker", Worker=Worker),
    }
