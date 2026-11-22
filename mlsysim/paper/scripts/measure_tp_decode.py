#!/usr/bin/env python3
"""Measure tensor-parallel decode latency and GPU-board energy for paper/data/gpu-tp-decode/plan.json.

Runs on one node with several NVIDIA GPUs, PyTorch, vLLM, and ``nvidia-ml-py``; it
does not import mlsysim. ``modal_tp_decode.py`` is one way to launch it. One call
measures one model on one device type:

    python paper/scripts/measure_tp_decode.py --device H100 --workload llama31_8b \\
        --out runs/h100-llama31-8b-1 --profile-dir traces/h100-llama31-8b-1 --order up --placement low

The parent process checks every GPU against the plan, records the topology,
measures every board's idle power and HBM read bandwidth, times a fixed CPU loop,
runs ``tp_collectives.py`` for each TP degree, and then starts one child process
per (TP degree, arm) so that each vLLM engine gets fresh GPU memory. TP = k uses
GPUs 0..k-1 (``--placement low``) or 8-k..7 (``high``) in PCI bus order, which is
also NVML's order; each engine checks that its first GPU's CUDA UUID is the NVML
UUID it expects.
``--order down`` reverses the order of TP degrees, arms, and batches.

Each trial follows ``measure_gpu_energy.py``: an idle phase, repeated one-token
generations (prefill), and repeated full generations; the analysis derives a
decode step from their difference. At every phase boundary the child synchronizes
its GPU and reads the cumulative energy counter, clocks, temperature, and
clock-event reasons of every GPU the engine uses. A background thread polls board
power as a cross-check. Every trial is appended to ``<out>/trials.jsonl`` as it
finishes, including warm-up and failed trials; ``<out>/manifest.json`` hashes that
file and indexes every trial. After its timed trials, a default-arm engine also
records two profiled generations (1 and 33 output tokens) per profile batch;
``tp_profile.py`` summarizes each trace into the manifest, and the raw traces stay
in ``--profile-dir``.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpu_energy_protocol as protocol  # noqa: E402

DEFAULT_PLAN = HERE.parent / "data" / "gpu-tp-decode" / "plan.json"
PLAN_SCHEMA = "mlsysim-tp-decode-plan/1"
RECORD_SCHEMA = "mlsysim-tp-decode-trial/1"
MANIFEST_SCHEMA = "mlsysim-tp-decode-manifest/1"
TRIALS_FILE = protocol.TRIALS_FILE
HARNESS = ("measure_tp_decode.py", "tp_collectives.py", "tp_profile.py", "gpu_energy_protocol.py")
TP_DEGREES = (1, 2, 4, 8)
ARMS = ("default", "nccl", "eager")
ENGINE_DONE = "engine finished"


# --------------------------------------------------------------------------- plan


def plan_problems(plan: dict) -> list[str]:
    """Everything wrong with a plan, empty when it is usable."""
    problems = []
    if plan.get("schema") != PLAN_SCHEMA:
        problems.append(f"schema must be {PLAN_SCHEMA!r}")
    for key in ("trials", "warmup_trials", "repeats"):
        minimum = {"trials": 2, "warmup_trials": 0, "repeats": 1}[key]
        if not isinstance(plan.get(key), int) or plan[key] < minimum:
            problems.append(f"{key} must be an integer >= {minimum}")
    for key in ("idle_seconds", "phase_min_seconds", "sample_interval_s", "counter_probe_seconds",
                "engine_watchdog_minutes"):
        value = plan.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            problems.append(f"{key} must be a positive number")
    devices = plan.get("devices", {})
    for name, device in devices.items():
        for key in ("registry", "modal_gpu", "expected_name"):
            if not device.get(key):
                problems.append(f"device {name}: missing {key}")
        if not isinstance(device.get("gpus"), int) or device["gpus"] < 1:
            problems.append(f"device {name}: gpus must be a positive integer")
        elif not str(device.get("modal_gpu", "")).endswith(f":{device['gpus']}"):
            problems.append(f"device {name}: modal_gpu must request {device['gpus']} GPUs")
    workloads = plan.get("workloads", {})
    for name, workload in workloads.items():
        problems += [f"workload {name}: {p}" for p in _workload_problems(workload)]
    arms = plan.get("arms", {})
    for name, arm in arms.items():
        if name not in ARMS or not isinstance(arm.get("vllm"), dict):
            problems.append(f"arm {name}: must be one of {ARMS} with a vllm settings object")
    for key, fields in (("collectives", ("batches", "ops_per_graph", "warm_replays", "timed_replays",
                                         "bus_bandwidth_bytes")),
                        ("profile", ("batches", "output_tokens", "arms")),
                        ("boards", ("read_bytes", "read_repeats", "idle_seconds")),
                        ("cpu_benchmark", ("loop_iterations",))):
        section = plan.get(key)
        if not isinstance(section, dict) or any(f not in section for f in fields):
            problems.append(f"{key} must give {', '.join(fields)}")
    for key, value in plan.get("repeats_overrides", {}).items():
        device_key, _, workload_key = key.partition(":")
        if device_key not in devices or workload_key not in workloads or not isinstance(value, int) or value < 1:
            problems.append(f"repeats_overrides {key!r} must name a device and workload and give a positive integer")
    seen = set()
    for config in plan.get("configs", []):
        cid = config.get("id")
        if not cid or cid in seen:
            problems.append(f"config id {cid!r} is missing or duplicated")
        seen.add(cid)
        device, workload = devices.get(config.get("device")), workloads.get(config.get("workload"))
        if device is None or workload is None or config.get("arm") not in arms:
            problems.append(f"config {cid}: unknown device, workload, or arm")
            continue
        if config.get("tp") not in TP_DEGREES or config["tp"] > device.get("gpus", 0):
            problems.append(f"config {cid}: tp must be one of {TP_DEGREES} and fit the node")
        for key, minimum in (("batch", 1), ("prompt_tokens", 1), ("output_tokens", 2)):
            if not isinstance(config.get(key), int) or config[key] < minimum:
                problems.append(f"config {cid}: {key} must be an integer >= {minimum}")
        if problems and problems[-1].startswith(f"config {cid}:"):
            continue
        engine = workload.get("vllm", {})
        if config["batch"] > engine.get("max_num_seqs", 0):
            problems.append(f"config {cid}: batch exceeds vllm.max_num_seqs")
        if config["batch"] * config["prompt_tokens"] > engine.get("max_num_batched_tokens", 0):
            problems.append(f"config {cid}: batch x prompt_tokens exceeds vllm.max_num_batched_tokens")
        if config["prompt_tokens"] + config["output_tokens"] > engine.get("max_model_len", 0):
            problems.append(f"config {cid}: prompt_tokens + output_tokens exceeds vllm.max_model_len")
    if not seen:
        problems.append("plan has no configs")
    return problems


def _workload_problems(workload: dict) -> list[str]:
    problems = []
    if workload.get("kind") != "generate":
        problems.append("kind must be generate")
    for key in ("registry", "hf_model", "attention_backend"):
        if not workload.get(key):
            problems.append(f"missing {key}")
    if not re.fullmatch(r"[0-9a-f]{40}", str(workload.get("hf_revision", ""))):
        problems.append("hf_revision must be a 40-character commit hash")
    weights = workload.get("weights_sha256")
    if not isinstance(weights, dict) or not weights or not all(
            re.fullmatch(r"[0-9a-f]{64}", str(v)) for v in weights.values()):
        problems.append("weights_sha256 must map each weight file to its SHA-256")
    if workload.get("precision") not in ("fp16", "bf16"):
        problems.append("precision must be fp16 or bf16")
    if not isinstance(workload.get("vocab_size"), int) or not isinstance(workload.get("tied_embeddings"), bool):
        problems.append("vocab_size (integer) and tied_embeddings (boolean) must be declared")
    efficiency = workload.get("efficiency")
    if not isinstance(efficiency, (int, float)) or not 0 < efficiency <= 1:
        problems.append("efficiency must be declared in (0, 1]")
    engine = workload.get("vllm")
    if not isinstance(engine, dict):
        return problems + ["needs a vllm settings object"]
    for key in ("max_model_len", "max_num_seqs", "max_num_batched_tokens"):
        if not isinstance(engine.get(key), int) or engine[key] < 1:
            problems.append(f"vllm.{key} must be a positive integer")
    # Every trial repeats its prompts, so a prefix cache would skip the measured prefill;
    # chunked prefill would interleave prefill with decode inside one generation.
    for key in ("enable_prefix_caching", "enable_chunked_prefill"):
        if engine.get(key) is not False:
            problems.append(f"vllm.{key} must be false")
    return problems


def load_plan(path: Path) -> dict:
    plan = json.loads(Path(path).read_text())
    problems = plan_problems(plan)
    if problems:
        raise ValueError("invalid plan:\n  " + "\n  ".join(problems))
    return plan


def engine_groups(plan: dict, configs: list[dict], order: str) -> list[tuple[int, str, list[dict]]]:
    """(TP degree, arm, configurations) for each engine process, in run order.

    Order "up" runs TP degrees and batches in increasing order and the arms as
    default, nccl, eager; "down" reverses all three.
    """
    reverse = order == "down"
    groups = []
    for tp in sorted({c["tp"] for c in configs}, reverse=reverse):
        for arm in (reversed(ARMS) if reverse else ARMS):
            mine = sorted((c for c in configs if c["tp"] == tp and c["arm"] == arm),
                          key=lambda c: c["batch"], reverse=reverse)
            if mine:
                groups.append((tp, arm, mine))
    return groups


def engine_settings(plan: dict, workload: dict, tp: int, arm: str, device: str) -> dict:
    """vLLM keyword arguments for one engine: the workload's settings, its declared memory override, the arm's."""
    settings = {**workload["vllm"], **plan["arms"][arm]["vllm"]}
    override = workload.get("memory_utilization_overrides", {}).get(f"{device}:{tp}")
    if override is not None:
        settings["gpu_memory_utilization"] = override
    if tp == 1:
        # One GPU runs in-process, as in the earlier single-GPU tests.
        settings.pop("distributed_executor_backend", None)
    return settings


def placement_indices(placement: str, tp: int, gpus: int) -> list[int]:
    """NVML indices of the GPUs an engine with ``tp`` workers uses."""
    if placement == "low":
        return list(range(tp))
    if placement == "high":
        return list(range(gpus - tp, gpus))
    raise ValueError(f"unknown placement {placement!r}")


# --------------------------------------------------------------------------- NVML


class Meter:
    """NVML access for a set of GPUs: identity, counters, and a background power sampler."""

    def __init__(self, indices: list[int], interval_s: float):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        self.indices = list(indices)
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.indices]
        self.interval_s = interval_s
        self.origin = time.perf_counter()
        self.samples: list[list[float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def now(self) -> float:
        return time.perf_counter() - self.origin

    def energy_mj(self) -> list[int]:
        return [int(self.nvml.nvmlDeviceGetTotalEnergyConsumption(h)) for h in self.handles]

    def identity(self, handle) -> dict:
        n = self.nvml

        def text(value):
            return value.decode() if isinstance(value, bytes) else value

        def maybe(fn, *args):
            try:
                return fn(*args)
            except n.NVMLError:
                return None

        cuda = maybe(n.nvmlSystemGetCudaDriverVersion)
        return {
            "name": text(n.nvmlDeviceGetName(handle)),
            "uuid": text(n.nvmlDeviceGetUUID(handle)),
            "pci_bus_id": text(n.nvmlDeviceGetPciInfo(handle).busId),
            "driver_version": text(n.nvmlSystemGetDriverVersion()),
            "cuda_driver_version": None if cuda is None else f"{cuda // 1000}.{(cuda % 1000) // 10}",
            "memory_total_bytes": n.nvmlDeviceGetMemoryInfo(handle).total,
            "power_limit_mw": maybe(n.nvmlDeviceGetPowerManagementLimit, handle),
            "enforced_power_limit_mw": maybe(n.nvmlDeviceGetEnforcedPowerLimit, handle),
            "max_sm_clock_mhz": maybe(n.nvmlDeviceGetMaxClockInfo, handle, n.NVML_CLOCK_SM),
            "max_mem_clock_mhz": maybe(n.nvmlDeviceGetMaxClockInfo, handle, n.NVML_CLOCK_MEM),
            "persistence_mode": maybe(n.nvmlDeviceGetPersistenceMode, handle),
        }

    def identities(self) -> list[dict]:
        return [self.identity(h) for h in self.handles]

    def memory_used_mb(self) -> list[int]:
        return [int(self.nvml.nvmlDeviceGetMemoryInfo(h).used // 2**20) for h in self.handles]

    def state(self) -> list[dict]:
        n = self.nvml
        reasons = getattr(n, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
            n, "nvmlDeviceGetCurrentClocksThrottleReasons")
        return [{
            "sm_clock_mhz": n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM),
            "mem_clock_mhz": n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_MEM),
            "temperature_c": n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU),
            "clock_event_reasons": int(reasons(h)),
        } for h in self.handles]

    def refresh_probe(self, seconds: float) -> dict:
        """Poll the first GPU's energy counter and power reading; keep each change (GPU idle)."""
        energy: list[list[float]] = []
        power: list[list[float]] = []
        polls, end, handle = 0, time.perf_counter() + seconds, self.handles[0]
        while time.perf_counter() < end:
            t = self.now()
            mj = int(self.nvml.nvmlDeviceGetTotalEnergyConsumption(handle))
            mw = float(self.nvml.nvmlDeviceGetPowerUsage(handle))
            polls += 1
            if not energy or energy[-1][1] != mj:
                energy.append([t, mj])
            if not power or power[-1][1] != mw:
                power.append([t, mw])
        return {"seconds": seconds, "polls": polls, "energy_changes": energy, "power_changes": power}

    def start_sampling(self) -> None:
        self.samples = []
        self._stop.clear()

        def loop():
            while not self._stop.is_set():
                self.samples.append([round(self.now(), 4)] + [
                    int(self.nvml.nvmlDeviceGetPowerUsage(h)) for h in self.handles])
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop_sampling(self) -> list[list[float]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        return self.samples

    @contextmanager
    def phase(self, record: dict, name: str, sync):
        sync()
        entry = {"t0": self.now(), "energy_mj_start": self.energy_mj(), "state_start": self.state()}
        yield entry
        sync()
        entry.update(t1=self.now(), energy_mj_end=self.energy_mj(), state_end=self.state())
        record["phases"][name] = entry


# --------------------------------------------------------------------------- engine child


def _prompts(seed: int, vocab: int, batch: int, prompt_tokens: int) -> list[dict]:
    rng = random.Random(seed)
    return [{"prompt_token_ids": [rng.randrange(vocab) for _ in range(prompt_tokens)]} for _ in range(batch)]


def _preemptions(llm) -> int | None:
    try:
        return sum(int(s.num_cumulative_preemption) for s in llm.llm_engine.scheduler)
    except Exception:  # a vLLM without the counter
        return None


def _request_itl_ms(outputs) -> float | None:
    """Median over requests of (finished - first token) / (tokens - 1) from vLLM's request metrics."""
    values = []
    for output in outputs:
        metrics = getattr(output, "metrics", None)
        first = getattr(metrics, "first_token_time", None)
        last = getattr(metrics, "finished_time", None) or getattr(metrics, "last_token_time", None)
        tokens = len(output.outputs[0].token_ids)
        if first is None or last is None or tokens < 2:
            return None
        values.append((last - first) / (tokens - 1) * 1000.0)
    values.sort()
    return values[len(values) // 2] if values else None


def _engine_details(llm, vllm, settings: dict, tp: int, workload: dict, dtype: str) -> dict:
    import torch

    details = {
        "engine": "vllm", "vllm_version": vllm.__version__, "torch_version": torch.__version__,
        "hf_model": workload["hf_model"], "hf_revision": workload["hf_revision"], "dtype": dtype,
        "attention_backend": os.environ["VLLM_ATTENTION_BACKEND"], "engine_args": settings,
        "tensor_parallel_size": tp,
    }
    cache = llm.llm_engine.cache_config
    details["kv_cache_gpu_blocks"] = cache.num_gpu_blocks
    details["kv_block_size"] = cache.block_size
    details["kv_capacity_tokens"] = int(cache.num_gpu_blocks) * int(cache.block_size)
    details["rank0_cuda_uuid"] = str(torch.cuda.get_device_properties(0).uuid)
    details["custom_allreduce"] = False
    details["pynccl"] = False
    if tp > 1:
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        ca = getattr(group, "ca_comm", None)
        nccl = getattr(group, "pynccl_comm", None)
        details["custom_allreduce"] = bool(ca is not None and not ca.disabled)
        details["pynccl"] = bool(nccl is not None and not nccl.disabled)
    return details


def run_engine(plan_path: Path, device_key: str, workload_key: str, tp: int, arm: str,
               config_ids: list[str], out: Path, profile_dir: Path | None, placement: str) -> int:
    """Child process: start one engine, measure its configurations, profile, and exit."""
    plan = load_plan(plan_path)
    workload = plan["workloads"][workload_key]
    configs = [next(c for c in plan["configs"] if c["id"] == cid) for cid in config_ids]
    settings = engine_settings(plan, workload, tp, arm, device_key)
    profile = plan["profile"]
    profiling = arm in profile["arms"] and profile_dir is not None
    os.environ["VLLM_ATTENTION_BACKEND"] = workload["attention_backend"]
    # This process synchronizes CUDA itself, and forking after CUDA is initialized is unsafe,
    # so vLLM's TP workers are spawned.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    trace_root = None
    if profiling:
        trace_root = profile_dir / f"tp{tp}-{arm}"
        trace_root.mkdir(parents=True, exist_ok=True)
        os.environ["VLLM_TORCH_PROFILER_DIR"] = str(trace_root)
    indices = placement_indices(placement, tp, plan["devices"][device_key]["gpus"])
    meter = Meter(indices, plan["sample_interval_s"])
    uuids = [m["uuid"] for m in meter.identities()]
    engine_file = out / f".engine-tp{tp}-{arm}.json"
    details: dict = {"tp": tp, "arm": arm, "placement": placement, "gpu_indices": indices, "gpu_uuids": uuids,
                     "configs": config_ids, "started_utc": _utc()}

    def write_details():
        engine_file.write_text(json.dumps(details, indent=2, sort_keys=True) + "\n")

    def record_failure(config, error):
        for trial in range(plan["warmup_trials"] + plan["trials"]):
            protocol.append_trial(out, _record(plan, config, trial, uuids, None, status="failed", error=error))

    try:
        import torch
        import vllm
        from vllm import SamplingParams

        dtype = {"fp16": "float16", "bf16": "bfloat16"}[workload["precision"]]
        t0 = time.perf_counter()
        llm = vllm.LLM(model=workload["hf_model"], revision=workload["hf_revision"],
                       tokenizer_revision=workload["hf_revision"], dtype=dtype, seed=plan["seed"],
                       tensor_parallel_size=tp, **settings)
        details["engine_start_seconds"] = time.perf_counter() - t0
        details.update(_engine_details(llm, vllm, settings, tp, workload, dtype))
        details["rank0_uuid_matches_gpu0"] = details["rank0_cuda_uuid"] in uuids[0]
    except Exception:
        error = traceback.format_exc()
        details["error"] = error
        print(f"the engine (tp{tp} {arm}) failed to start:\n{error}", flush=True)
        write_details()
        for config in configs:
            record_failure(config, "the vLLM engine failed to start:\n" + error)
        print(ENGINE_DONE, flush=True)
        return 0
    write_details()

    vocab = llm.get_tokenizer().vocab_size  # base vocabulary, no special tokens
    greedy = dict(temperature=0.0, ignore_eos=True, detokenize=False)

    def sync():
        torch.cuda.synchronize()

    for config in configs:
        needed = config["batch"] * (config["prompt_tokens"] + config["output_tokens"])
        if details["kv_capacity_tokens"] < needed:
            record_failure(config, f"KV cache holds {details['kv_capacity_tokens']} tokens, the batch needs {needed}")
            continue
        prompts = _prompts(plan["seed"], vocab, config["batch"], config["prompt_tokens"])
        params = {"prefill": SamplingParams(max_tokens=1, **greedy),
                  "generate": SamplingParams(max_tokens=config["output_tokens"], **greedy)}
        for trial in range(plan["warmup_trials"] + plan["trials"]):
            record = _record(plan, config, trial, uuids, details)
            meter.start_sampling()
            try:
                before = _preemptions(llm)
                with meter.phase(record, "idle", sync):
                    time.sleep(plan["idle_seconds"])
                for name, sampling in params.items():
                    tokens = sampling.max_tokens
                    with meter.phase(record, name, sync) as phase:
                        count, start = 0, time.perf_counter()
                        while True:
                            outputs = llm.generate(prompts, sampling, use_tqdm=False)
                            count += 1
                            lengths = sorted({len(o.outputs[0].token_ids) for o in outputs})
                            if len(outputs) != config["batch"] or lengths != [tokens]:
                                raise RuntimeError(f"{name}: {len(outputs)} outputs of lengths {lengths}, "
                                                   f"expected {config['batch']} of {tokens}")
                            if time.perf_counter() - start >= plan["phase_min_seconds"]:
                                break
                        phase["units"] = count
                        phase["output_tokens"] = tokens
                        if name == "generate":
                            phase["request_itl_ms"] = _request_itl_ms(outputs)
                after = _preemptions(llm)
                record["preemptions"] = None if before is None or after is None else after - before
                if record["preemptions"]:
                    raise RuntimeError(f"the scheduler preempted {record['preemptions']} requests")
            except Exception:
                record.update(status="failed", error=traceback.format_exc())
            record["samples"] = meter.stop_sampling()
            protocol.append_trial(out, record)
            last = (record["error"] or "").strip().splitlines()[-1:] or [""]
            print(f"{config['id']} trial {trial}: {record['status']} {last[0][:200]}".rstrip(), flush=True)

    if profiling:
        import tp_profile

        details["profile"] = {}
        for batch in profile["batches"]:
            if not any(c["batch"] == batch for c in configs):
                continue
            prompts = _prompts(plan["seed"], vocab, batch, configs[0]["prompt_tokens"])
            entry = {}
            for tokens in (1, profile["output_tokens"]):
                target = trace_root / f"b{batch}-t{tokens}"
                try:
                    existing = set(trace_root.glob("*.pt.trace.json*"))
                    t0 = time.perf_counter()
                    llm.start_profile()
                    llm.generate(prompts, SamplingParams(max_tokens=tokens, **greedy), use_tqdm=False)
                    llm.stop_profile()
                    new = []
                    for _ in range(300):  # each worker writes its trace on stop
                        new = sorted(set(trace_root.glob("*.pt.trace.json*")) - existing)
                        if len(new) >= tp:
                            break
                        time.sleep(1)
                    target.mkdir(exist_ok=True)
                    summaries = []
                    for path in new:
                        moved = target / path.name
                        shutil.move(str(path), moved)
                        summary = tp_profile.summarize(moved, decode_steps=tokens - 1)
                        summary["file"] = moved.name
                        summary["driver"] = f"_{os.getpid()}." in moved.name
                        summaries.append(summary)
                    entry[str(tokens)] = {"seconds": time.perf_counter() - t0, "ranks": summaries}
                except Exception:
                    entry[str(tokens)] = {"error": traceback.format_exc()}
            details["profile"][str(batch)] = entry
            write_details()

    details["finished_utc"] = _utc()
    write_details()
    print(ENGINE_DONE, flush=True)
    try:
        llm.llm_engine.model_executor.shutdown()
    except Exception:  # an executor without shutdown, or one that is already down
        pass
    del llm
    gc.collect()
    return 0


def _record(plan, config, trial, uuids, details, status="ok", error=None) -> dict:
    return {
        "schema": RECORD_SCHEMA, "config_id": config["id"], "trial": trial,
        "warmup": trial < plan["warmup_trials"], "tp": config["tp"], "arm": config["arm"],
        "batch": config["batch"], "gpu_uuids": uuids,
        "custom_allreduce": None if details is None else details.get("custom_allreduce"),
        "phases": {}, "status": status, "error": error,
    }


# --------------------------------------------------------------------------- container parent


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def environment() -> dict:
    try:
        import torch
    except ImportError:
        torch = None
    try:
        cpus_usable = len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        cpus_usable = None
    try:
        cgroup_cpu_max = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
    except OSError:
        cgroup_cpu_max = None
    try:
        topology = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True,
                                  timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        topology = None
    shm = shutil.disk_usage("/dev/shm").total if Path("/dev/shm").exists() else None
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "cpus_usable": cpus_usable, "cgroup_cpu_max": cgroup_cpu_max,
        "dev_shm_bytes": shm, "nvidia_smi_topo": topology,
        "torch_version": None if torch is None else torch.__version__,
        "torch_cuda_version": None if torch is None else torch.version.cuda,
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        "modal_region": os.environ.get("MODAL_REGION"),
        "modal_cloud_provider": os.environ.get("MODAL_CLOUD_PROVIDER"),
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                     if d.metadata["Name"]},
    }


def _child_env(indices: list[int], extra: dict | None = None) -> dict:
    """Environment of a child that may use only these GPUs.

    vLLM 0.6.4 reads CUDA_VISIBLE_DEVICES as integers, so the GPUs are named by index
    in PCI bus order, the order NVML uses; engines check the mapping by UUID.
    """
    return {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in indices), **(extra or {})}


def _run_child(command: list[str], env: dict, limit_s: float, done_marker: str | None,
               keep: str | None = None) -> dict:
    """Run a child in its own process group; stop the whole group when it ends or runs out of time.

    ``keep`` is a regular expression; every distinct output line matching it is returned.
    """
    start = time.monotonic()
    process = subprocess.Popen(command, env=env, start_new_session=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    done_at, timed_out, tail, kept = None, False, [], {}
    pattern = re.compile(keep) if keep else None

    def reader():
        nonlocal done_at
        for line in process.stdout:
            if pattern is not None and pattern.search(line):
                kept.setdefault(re.sub(r"^\S+:\d+:\d+ ", "", line.strip()), None)
                continue
            print(line, end="", flush=True)
            tail.append(line)
            del tail[:-200]
            if done_marker and line.strip() == done_marker:
                done_at = time.monotonic()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    while process.poll() is None:
        time.sleep(2)
        now = time.monotonic()
        # vLLM sometimes hangs on exit after its work is done; give it two minutes.
        if done_at is not None and now - done_at > 120:
            break
        if now - start > limit_s:
            timed_out = True
            break
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    else:
        # The child exited; its spawned workers share its process group.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    thread.join(timeout=10)
    return {"exit_code": process.returncode, "finished": done_at is not None, "timed_out": timed_out,
            "seconds": time.monotonic() - start, "output_tail": "".join(tail[-40:]), "kept": list(kept)}


def _wait_for_free_memory(meter: Meter, limit_mb: int = 2048, seconds: float = 180) -> list[int]:
    end = time.monotonic() + seconds
    used = meter.memory_used_mb()
    while max(used) > limit_mb and time.monotonic() < end:
        time.sleep(3)
        used = meter.memory_used_mb()
    return used


def write_manifest(run_dir: Path, header: dict) -> Path:
    path = Path(run_dir) / TRIALS_FILE
    records = protocol.read_trials(path) if path.exists() else []
    trials = [{"line": i, "config_id": r["config_id"], "trial": r["trial"], "warmup": r["warmup"],
               "status": r["status"]} for i, r in enumerate(records)]
    manifest = {"schema": MANIFEST_SCHEMA, **header, "trials_file": TRIALS_FILE,
                "trials_sha256": protocol.sha256_file(path) if path.exists() else None, "trials": trials}
    out = Path(run_dir) / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return out


def cpu_benchmark(iterations: int) -> dict:
    """Seconds for a fixed single-thread Python loop, and the host CPU's model name."""
    start = time.perf_counter()
    total = 0
    for i in range(iterations):
        total += i & 7
    seconds = time.perf_counter() - start
    fields = {}
    try:  # the first processor's identity; sandboxes may leave out "model name"
        for line in Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines():
            key, _, value = line.partition(":")
            if key.strip() in ("vendor_id", "cpu family", "model", "model name", "stepping", "cpu MHz"):
                fields[key.strip()] = value.strip()
    except OSError:
        pass
    model = fields.get("model name") or " ".join(
        f"{k}={fields[k]}" for k in ("vendor_id", "cpu family", "model", "stepping") if k in fields) or None
    return {"iterations": iterations, "seconds": seconds, "cpu_model": model, "cpuinfo": fields,
            "checksum": total}


# NCCL transport lines worth keeping: how each channel connects, and NVLS or network use.
NCCL_TRANSPORT = r"NCCL INFO .*(via (P2P|SHM|NET|NVLS|CUMEM)|NVLS|Using network|NCCL_P2P|P2P is disabled)"


def measure(plan_path: Path, device_key: str, workload_key: str, out: Path, profile_dir: Path | None,
            order: str, placement: str, config_ids: list[str]) -> int:
    plan = load_plan(plan_path)
    device = plan["devices"][device_key]
    workload = plan["workloads"][workload_key]
    configs = [c for c in plan["configs"] if c["device"] == device_key and c["workload"] == workload_key
               and (not config_ids or c["id"] in config_ids)]
    if not configs:
        raise SystemExit("no configurations for this device and workload")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; give each run a new directory")
    out.mkdir(parents=True, exist_ok=True)
    meter = Meter(list(range(device["gpus"])), plan["sample_interval_s"])
    try:
        count = meter.nvml.nvmlDeviceGetCount()
    except Exception:
        count = None
    gpus = meter.identities()
    uuids = [g["uuid"] for g in gpus]
    header = {
        "device_key": device_key, "workload": workload_key, "order": order, "placement": placement,
        "gpus": gpus, "gpu_count": count, "plan_sha256": protocol.sha256_file(plan_path),
        "harness_sha256": {name: protocol.sha256_file(HERE / name) for name in HARNESS},
        "environment": environment(), "started_utc": _utc(),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "configs": [c["id"] for c in configs],
    }
    problems = [f"GPU {i}: {p}" for i, g in enumerate(gpus)
                for p in protocol.device_problems(g, device["expected_name"])]
    if count != device["gpus"]:
        problems.append(f"the node has {count} GPUs, the plan expects {device['gpus']}")
    if problems:
        header["aborted"] = problems
        write_manifest(out, header)
        print("refusing to measure:", "; ".join(problems), file=sys.stderr)
        return 2
    header["counter_probe"] = meter.refresh_probe(plan["counter_probe_seconds"])

    # Every board, before any engine: idle power from the energy counters, then HBM read bandwidth.
    boards = plan["boards"]
    e0, t0 = meter.energy_mj(), time.perf_counter()
    time.sleep(boards["idle_seconds"])
    e1, t1 = meter.energy_mj(), time.perf_counter()
    idle_w = [protocol.counter_delta_mj(a, b) / 1000.0 / (t1 - t0) for a, b in zip(e0, e1)]
    result_file = out / ".boards.json"
    command = [sys.executable, str(HERE / "tp_collectives.py"), "--boards", "--read-bytes",
               str(boards["read_bytes"]), "--repeats", str(boards["read_repeats"]), "--out", str(result_file)]
    run = _run_child(command, _child_env(list(range(device["gpus"]))), 15 * 60, None)
    bandwidth = json.loads(result_file.read_text()) if result_file.exists() else {"error": run["output_tail"]}
    if result_file.exists():
        result_file.unlink()
    header["boards"] = {"idle_w": idle_w, "state": meter.state(), "read_bandwidth": bandwidth,
                        "process": {k: v for k, v in run.items() if k not in ("output_tail", "kept")}}
    header["cpu_benchmark"] = cpu_benchmark(plan["cpu_benchmark"]["loop_iterations"])
    _wait_for_free_memory(meter)

    collectives = {}
    hidden = _config_value(workload, "hidden_size")
    for tp in sorted({c["tp"] for c in configs if c["tp"] > 1}):
        indices = placement_indices(placement, tp, device["gpus"])
        engine_uuids = [uuids[i] for i in indices]
        result_file = out / f".collectives-tp{tp}.json"
        section = plan["collectives"]
        command = [sys.executable, str(HERE / "tp_collectives.py"), "--tp", str(tp), "--hidden", str(hidden),
                   "--vocab", str(workload["vocab_size"]),
                   "--batches", ",".join(str(b) for b in section["batches"]),
                   "--ops", str(section["ops_per_graph"]), "--warm", str(section["warm_replays"]),
                   "--timed", str(section["timed_replays"]), "--bus-bytes", str(section["bus_bandwidth_bytes"]),
                   "--out", str(result_file)]
        run = _run_child(command, _child_env(indices, {"NCCL_DEBUG": "INFO"}), 20 * 60, None,
                         keep=NCCL_TRANSPORT)
        entry = {"gpu_uuids": engine_uuids, "nccl_transport": run["kept"],
                 "run": {k: v for k, v in run.items() if k not in ("output_tail", "kept")}}
        if result_file.exists():
            entry.update(json.loads(result_file.read_text()))
            result_file.unlink()
        else:
            entry["error"] = run["output_tail"]
        collectives[str(tp)] = entry
        _wait_for_free_memory(meter)
    header["collectives"] = collectives

    engines = []
    total = plan["warmup_trials"] + plan["trials"]
    for tp, arm, group in engine_groups(plan, configs, order):
        indices = placement_indices(placement, tp, device["gpus"])
        engine_uuids = [uuids[i] for i in indices]
        command = [sys.executable, str(Path(__file__).resolve()), "--engine", "--plan", str(plan_path),
                   "--device", device_key, "--workload", workload_key, "--tp", str(tp), "--arm", arm,
                   "--placement", placement, "--out", str(out)]
        if profile_dir is not None:
            command += ["--profile-dir", str(profile_dir)]
        for config in group:
            command += ["--config", config["id"]]
        before = len(protocol.read_trials(out / TRIALS_FILE)) if (out / TRIALS_FILE).exists() else 0
        run = _run_child(command, _child_env(indices), plan["engine_watchdog_minutes"] * 60, ENGINE_DONE)
        engine_file = out / f".engine-tp{tp}-{arm}.json"
        details = json.loads(engine_file.read_text()) if engine_file.exists() else {"tp": tp, "arm": arm}
        if engine_file.exists():
            engine_file.unlink()
        details["process"] = {k: v for k, v in run.items() if k != "kept"}
        details["gpu_memory_used_mb_after"] = _wait_for_free_memory(meter)
        # Every configuration ends up with a record for every trial, even if the child died.
        records = protocol.read_trials(out / TRIALS_FILE) if (out / TRIALS_FILE).exists() else []
        done = {(r["config_id"], r["trial"]) for r in records[before:]}
        for config in group:
            for trial in range(total):
                if (config["id"], trial) not in done:
                    reason = "the engine process timed out" if run["timed_out"] else "the engine process ended early"
                    protocol.append_trial(out, _record(plan, config, trial, engine_uuids, None,
                                                       status="failed", error=f"{reason}:\n{run['output_tail']}"))
        engines.append(details)
    header["engines"] = engines
    header["finished_utc"] = _utc()
    write_manifest(out, header)
    return 0


def _config_value(workload: dict, key: str):
    """A value from the pinned config.json in the local Hugging Face cache (offline)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(workload["hf_model"], "config.json", revision=workload["hf_revision"])
    return json.loads(Path(path).read_text())[key]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--device", required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument("--order", choices=("up", "down"), default="up")
    parser.add_argument("--placement", choices=("low", "high"), default="low")
    parser.add_argument("--config", action="append", default=[])
    parser.add_argument("--engine", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--tp", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--arm", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.engine:
        return run_engine(args.plan, args.device, args.workload, args.tp, args.arm, args.config, args.out,
                          args.profile_dir, args.placement)
    return measure(args.plan, args.device, args.workload, args.out, args.profile_dir, args.order, args.placement,
                   args.config)


if __name__ == "__main__":
    raise SystemExit(main())
