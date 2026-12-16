#!/usr/bin/env python3
"""Measure one pod run of the follow-up TP decode test (paper/data/gpu-tp-followup/plan.json).

Runs on one node with 8 NVIDIA GPUs and one Python environment per vLLM version,
each with ``tp-decode-probe`` installed. It does not import mlsysim.

    python measure.py --pod-type H100-A --run 1 --out RUN_DIR --trace-dir TRACE_DIR \\
        --python v064=/opt/v064/bin/python --python v035=/opt/v035/bin/python

The parent (any of the environments' Pythons) checks the GPUs, starts the clock
sampler, measures idle power, tests the probe's launch gate on every GPU in every
environment (and refuses the run if it fails), runs the bandwidth probe in every
environment, times the CPU loop, runs the first test's collectives benchmark, and then
starts one engine child per (vLLM version, model, TP degree, max_model_len) in the
declared order.

Each engine child creates the probe's control file, starts vLLM, checks that the
engine step and every rank run the probe and that each rank's launch gate works,
and then for each configuration:

1. calibrates the GPU sleep when the configuration uses it;
2. sets the configuration's knob and runs the first test's timed trials (idle,
   repeated one-token generations, repeated full generations; the decode step is
   their difference);
3. checks from the probe's counters that the knob acted where it should and nowhere
   else;
4. runs the span generations (CUDA events on every rank, read after each one) with
   the knob still set;
5. times the CPU loop.

After the last configuration it profiles, with every knob cleared, one window of
decode steps around the mean context for each configuration that has a profile, and
summarizes the traces on the pod. No measurement follows a profile in an engine.

Outputs in RUN_DIR: ``trials.jsonl`` (as in the first test), ``spans.jsonl`` (one
summary per span generation), ``profiles.jsonl``, ``sampler.csv.gz`` and
``manifest.json``. Raw per-step spans and profiler traces go to TRACE_DIR.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "probe"))
import gpu_energy_protocol as protocol  # noqa: E402
import measure_tp_decode as first  # noqa: E402  (the first test's harness, imported and not changed)
import profile_summary  # noqa: E402
from tp_decode_probe import ENV as PROBE_ENV  # noqa: E402
from tp_decode_probe import control as ctl  # noqa: E402

DEFAULT_PLAN = SCRIPTS.parent / "data" / "gpu-tp-followup" / "plan.json"
PLAN_SCHEMA = "mlsysim-tp-followup-plan/1"
RECORD_SCHEMA = "mlsysim-tp-followup-trial/1"
MANIFEST_SCHEMA = "mlsysim-tp-followup-manifest/1"
TRIALS_FILE = protocol.TRIALS_FILE
SPANS_FILE = "spans.jsonl"
PROFILES_FILE = "profiles.jsonl"
SAMPLER_FILE = "sampler.csv.gz"
HARNESS = {
    "measure.py": HERE / "measure.py", "profile_summary.py": HERE / "profile_summary.py",
    "sampler.py": HERE / "sampler.py", "bandwidth.py": HERE / "bandwidth.py",
    "probe/__init__.py": HERE / "probe" / "tp_decode_probe" / "__init__.py",
    "probe/control.py": HERE / "probe" / "tp_decode_probe" / "control.py",
    "probe/runtime.py": HERE / "probe" / "tp_decode_probe" / "runtime.py",
    "measure_tp_decode.py": SCRIPTS / "measure_tp_decode.py", "tp_collectives.py": SCRIPTS / "tp_collectives.py",
    "gpu_energy_protocol.py": SCRIPTS / "gpu_energy_protocol.py",
}
VERSIONS = ("v064", "v035")
VERSION_TAGS = {"v064": ctl.V064, "v035": ctl.V035}
KNOBS = ("none", "driver_delay", "worker_delay", "gpu_sleep")
BLOCKS = ("host", "controls", "main70b", "anchor70b")
SCHEDULE = (("up", "low"), ("down", "high"), ("down", "low"), ("up", "high"))
ENGINE_DONE = first.ENGINE_DONE
GREEDY = dict(temperature=0.0, ignore_eos=True, detokenize=False)
CHECK_TOKENS = 8
GATE_CHECK_S = 300  # the launch gate's check before any engine: CUDA start-up on every GPU and a 2 ms test


# --------------------------------------------------------------------------- plan


def plan_problems(plan: dict) -> list[str]:
    problems = []
    if plan.get("schema") != PLAN_SCHEMA:
        problems.append(f"schema must be {PLAN_SCHEMA!r}")
    for key in ("trials", "warmup_trials", "repeats", "seed"):
        if not isinstance(plan.get(key), int):
            problems.append(f"{key} must be an integer")
    for key in ("idle_seconds", "phase_min_seconds", "sample_interval_s", "counter_probe_seconds",
                "engine_watchdog_minutes"):
        value = plan.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            problems.append(f"{key} must be a positive number")
    versions, pods, workloads = plan.get("versions", {}), plan.get("pod_types", {}), plan.get("workloads", {})
    if set(versions) - set(VERSIONS):
        problems.append(f"versions must be among {VERSIONS}")
    for name, pod in pods.items():
        if pod.get("device") not in plan.get("devices", {}):
            problems.append(f"pod type {name}: unknown device")
        if not pod.get("versions") or set(pod["versions"]) - set(versions):
            problems.append(f"pod type {name}: unknown versions")
    for key in ("probe", "rules", "bandwidth", "sampler", "collectives", "boards", "cpu_benchmark"):
        if not isinstance(plan.get(key), dict):
            problems.append(f"{key} must be an object")
    seen = set()
    for c in plan.get("configs", []):
        cid = c.get("id")
        if not cid or cid in seen:
            problems.append(f"config id {cid!r} is missing or duplicated")
        seen.add(cid)
        pod, workload = pods.get(c.get("pod_type")), workloads.get(c.get("workload"))
        if pod is None or workload is None or c.get("version") not in pod.get("versions", ()):
            problems.append(f"config {cid}: unknown pod type, workload or version")
            continue
        if c.get("device") != pod["device"] or c.get("tp") not in (1, 2, 4, 8) or c.get("block") not in BLOCKS:
            problems.append(f"config {cid}: device, tp or block is wrong")
        knob = c.get("knob", {})
        if knob.get("kind") not in KNOBS or (knob["kind"] in ("driver_delay", "worker_delay")
                                             and not (isinstance(knob.get("ms"), (int, float)) and knob["ms"] > 0)):
            problems.append(f"config {cid}: bad knob {knob}")
        if knob.get("kind") == "worker_delay" and c.get("tp", 1) < 2:
            problems.append(f"config {cid}: a worker delay needs TP >= 2")
        if knob.get("kind") != "none" and c.get("profile"):
            problems.append(f"config {cid}: only configurations without a knob are profiled")
        engine = workload.get("vllm", {})
        if c.get("batch", 0) > engine.get("max_num_seqs", 0):
            problems.append(f"config {cid}: batch exceeds max_num_seqs")
        if c.get("batch", 0) * c.get("prompt_tokens", 0) > engine.get("max_num_batched_tokens", 0):
            problems.append(f"config {cid}: batch x prompt exceeds max_num_batched_tokens")
        if c.get("prompt_tokens", 0) + c.get("output_tokens", 0) > c.get("max_model_len", 0):
            problems.append(f"config {cid}: prompt + output exceeds max_model_len")
        if c.get("output_tokens", 0) < plan.get("probe", {}).get("profile_steps", 0) + 2 and c.get("profile"):
            problems.append(f"config {cid}: too few output tokens for the profile window")
    if not seen:
        problems.append("plan has no configs")
    return problems


def load_plan(path: Path) -> dict:
    plan = json.loads(Path(path).read_text())
    problems = plan_problems(plan)
    if problems:
        raise ValueError("invalid plan:\n  " + "\n  ".join(problems))
    return plan


def schedule(run: int) -> tuple[str, str]:
    """(order, placement) of repeat ``run`` (1-based), as in the first test."""
    return SCHEDULE[(run - 1) % len(SCHEDULE)]


def version_order(versions: list[str], tp: int, run: int) -> list[str]:
    """Run 1 does v064 first at TP 1 and 4 and v035 first at TP 2 and 8; run 2 mirrors it."""
    if len(versions) == 1:
        return list(versions)
    first_v064 = (tp in (1, 4)) == (run % 2 == 1)
    return ["v064", "v035"] if first_v064 else ["v035", "v064"]


def engine_plan(plan: dict, pod_type: str, run: int, only: list[str] | None = None) -> list[dict]:
    """The engines of one pod run, in run order, each with its configurations in run order."""
    order, _ = schedule(run)
    reverse = order == "down"
    configs = [c for c in plan["configs"] if c["pod_type"] == pod_type and (not only or c["id"] in only)]
    versions = plan["pod_types"][pod_type]["versions"]
    engines = []
    for workload in ("llama31_8b", "llama31_70b"):
        keys = sorted({(c["tp"], c["max_model_len"]) for c in configs if c["workload"] == workload}, reverse=reverse)
        for tp, max_len in keys:
            for version in version_order(versions, tp, run):
                mine = [c for c in configs if c["workload"] == workload and c["tp"] == tp
                        and c["max_model_len"] == max_len and c["version"] == version]
                base = sorted((c for c in mine if c["block"] != "controls"),
                              key=lambda c: (c["batch"], c["output_tokens"]), reverse=reverse)
                controls = [c for c in mine if c["block"] == "controls"]
                if base or controls:
                    engines.append({"version": version, "workload": workload, "tp": tp, "max_model_len": max_len,
                                    "configs": [c["id"] for c in base + controls]})
    return engines


def engine_settings(plan: dict, workload: dict, version: str, tp: int, max_model_len: int, device: str) -> dict:
    settings = {**workload["vllm"], **plan["versions"][version]["engine_args"], "max_model_len": max_model_len}
    override = workload.get("memory_utilization_overrides", {}).get(f"{device}:{tp}")
    if override is not None:
        settings["gpu_memory_utilization"] = override
    if tp == 1:
        settings.pop("distributed_executor_backend", None)
    return settings


def knob_values(config: dict, sleep_cycles: int = 0) -> dict:
    kind, ms = config["knob"]["kind"], config["knob"]["ms"]
    return {"driver_delay_ns": int(round(ms * 1e6)) if kind == "driver_delay" else 0,
            "worker_delay_ns": int(round(ms * 1e6)) if kind == "worker_delay" else 0,
            "gpu_sleep_cycles": sleep_cycles if kind == "gpu_sleep" else 0}


def profile_window(config: dict, steps: int) -> int:
    """First decode step of the window, centred on the mean context."""
    return max(1, config["output_tokens"] // 2 - steps // 2)


# --------------------------------------------------------------------------- probe checks


def slot_delta(before: dict, after: dict) -> dict:
    out = {}
    for slot, s in after.items():
        b = before.get(slot, {})
        out[slot] = {k: s[k] - b.get(k, 0) for k in ("steps", "replays", "delays", "sleeps", "errors", "overflow")}
    return out


def probe_trouble(before: dict, after: dict) -> dict:
    """Errors and ring overflows the probe counted between two readings of the control file, over all slots."""
    delta = slot_delta(before, after)
    return {"probe_errors": sum(d["errors"] for d in delta.values()),
            "probe_overflow": sum(d["overflow"] for d in delta.values())}


def replay_problems(short: dict, long: dict, tp: int) -> list[str]:
    """Two check generations of different lengths: each extra step must replay exactly one CUDA graph on every
    rank, as the span rule needs (one full decode graph per step). Prefill and any extra step cancel out."""
    problems = []
    for rank in range(tp):
        slot = ctl.worker_slot(rank)
        a, b = short.get(slot) or {}, long.get(slot) or {}
        steps = b.get("steps", 0) - a.get("steps", 0)
        replays = b.get("replays", 0) - a.get("replays", 0)
        if steps <= 0 or replays != steps:
            problems.append(f"rank {rank}: {replays} more graph replays for {steps} more steps, expected one per "
                            "decode step (is the decode CUDA graph full?)")
    return problems


def knob_problems(config: dict, delta: dict) -> list[str]:
    """Did the knob act where it should, and only there, during the timed trials?"""
    kind, tp = config["knob"]["kind"], config["tp"]
    problems = []
    expected = [0] + [ctl.worker_slot(r) for r in range(tp)]
    for slot in expected:
        d = delta.get(slot)
        name = "engine step" if slot == 0 else f"rank {slot - 1}"
        if d is None or d["steps"] <= 0:
            problems.append(f"{name}: no steps")
            continue
        if d["errors"]:
            problems.append(f"{name}: {d['errors']} probe errors")
        want_delays = ((kind == "driver_delay" and slot == 0)
                       or (kind == "worker_delay" and slot >= ctl.worker_slot(1)))
        if want_delays and d["delays"] != d["steps"]:
            problems.append(f"{name}: {d['delays']} delays in {d['steps']} steps")
        if not want_delays and d["delays"]:
            problems.append(f"{name}: {d['delays']} delays where none were set")
        if slot != 0:
            if kind == "gpu_sleep" and not 0 < d["sleeps"] <= d["steps"]:
                problems.append(f"{name}: {d['sleeps']} GPU sleeps in {d['steps']} steps")
            if kind != "gpu_sleep" and d["sleeps"]:
                problems.append(f"{name}: {d['sleeps']} GPU sleeps where none were set")
    return problems


def span_summary(ranks: list[dict], output_tokens: int) -> dict:
    """One span generation: T on rank 0, Gm = mean over decode steps of the minimum over ranks of X - L,
    and the part of Gm that comes from the graph launch call."""
    by_rank = {r["rank"]: r["steps"] for r in ranks}
    out = {"ranks": sorted(by_rank), "steps_by_rank": {str(k): len(v) for k, v in sorted(by_rank.items())}}
    if 0 not in by_rank:
        return {**out, "error": "no rank 0"}
    counts = {len(v) for v in by_rank.values()}
    if len(counts) != 1:
        return {**out, "error": f"ranks recorded different step counts {sorted(counts)}"}
    n = counts.pop()
    is_decode = [all(by_rank[r][i][4] == 1 and by_rank[r][i][1] is not None and by_rank[r][i][2] is not None
                     for r in by_rank) for i in range(n)]
    # The longest run of consecutive decode steps is the generation's decode phase. With a large
    # batch, vLLM 0.35.0 can run a decode step for the first requests between two prefill chunks.
    # Such a step decodes part of the batch only, so it is left out and counted.
    runs, begin = [], None
    for i, flag in enumerate([*is_decode, False]):
        if flag and begin is None:
            begin = i
        elif not flag and begin is not None:
            runs.append(range(begin, i))
            begin = None
    decode = list(max(runs, key=len, default=range(0)))
    out["decode_steps"] = len(decode)
    out["other_steps"] = n - len(decode)
    out["stray_decode_steps"] = sum(is_decode) - len(decode)
    if len(decode) < max(2, output_tokens - 2):
        return {**out, "error": f"{len(decode)} consecutive decode steps expected about {output_tokens}"}
    l0 = [by_rank[0][i][1] for i in decode]
    out["t_ms"] = (l0[-1] - l0[0]) / (len(decode) - 1)
    forward = {r: [by_rank[r][i][2] - by_rank[r][i][1] for i in decode] for r in by_rank}
    mins = [min(forward[r][j] for r in by_rank) for j in range(len(decode))]
    out["gm_ms"] = statistics.fmean(mins)
    out["forward_ms_by_rank"] = {str(r): statistics.fmean(v) for r, v in sorted(forward.items())}
    least = [min(by_rank, key=lambda r: forward[r][j]) for j in range(len(decode))]
    out["min_rank_counts"] = {str(r): least.count(r) for r in sorted(by_rank)}
    # Without the call, a rank's span is X - L less its own call time. The call's part of Gm is the
    # difference between the two minimums, because the ranks' calls take different times.
    launches = {r: [by_rank[r][i][5] if len(by_rank[r][i]) > 5 else None for i in decode] for r in by_rank}
    out["launch_ms"] = None
    if not any(None in v for v in launches.values()):
        without = [min(forward[r][j] - launches[r][j] for r in by_rank) for j in range(len(decode))]
        out["launch_ms"] = out["gm_ms"] - statistics.fmean(without)
        out["launch_ms_by_rank"] = {str(r): statistics.fmean(v) for r, v in sorted(launches.items())}
    out["entry_to_launch_ms_by_rank"] = {
        str(r): statistics.fmean(by_rank[r][i][1] - by_rank[r][i][0] for i in decode) for r in sorted(by_rank)}
    z = [by_rank[0][i][3] - by_rank[0][i][2] for i in decode if by_rank[0][i][3] is not None]
    out["rank0_forward_end_to_step_end_ms"] = statistics.fmean(z) if z else None
    return out


# --------------------------------------------------------------------------- engine child


def on_workers(llm, version: str, method: str, *args) -> list:
    """Call a probe method on every TP rank's worker; results in rank order."""
    if version == "v064":
        executor = llm.llm_engine.model_executor
        if hasattr(executor, "_run_workers"):
            results = executor._run_workers(method, *args)
        else:
            results = [getattr(executor.driver_worker, method)(*args)]
    else:
        results = llm.collective_rpc(method, args=tuple(args))
    return sorted(results, key=lambda r: r.get("rank", 0) if isinstance(r, dict) else 0)


def kv_capacity(llm, version: str) -> tuple[int | None, int | None]:
    try:
        cache = llm.llm_engine.cache_config if version == "v064" else llm.llm_engine.vllm_config.cache_config
        return int(cache.num_gpu_blocks), int(cache.block_size)
    except Exception:
        return None, None


def engine_facts(llm, version: str) -> dict:
    facts = {}
    if version == "v035":
        try:
            config = llm.llm_engine.vllm_config
            facts["async_scheduling"] = config.scheduler_config.async_scheduling
            facts["cudagraph_mode"] = str(config.compilation_config.cudagraph_mode)
            facts["attention_backend_setting"] = str(config.attention_config.backend)
        except Exception as error:
            facts["error"] = repr(error)
    return facts


def _record(plan, config, trial, uuids, status="ok", error=None) -> dict:
    return {"schema": RECORD_SCHEMA, "config_id": config["id"], "trial": trial,
            "warmup": trial < plan["warmup_trials"], "tp": config["tp"], "version": config["version"],
            "batch": config["batch"], "knob": config["knob"], "gpu_uuids": uuids, "phases": {}, "status": status,
            "error": error}


def run_engine(args) -> int:
    plan = load_plan(args.plan)
    version, tp = args.version, args.tp
    workload = plan["workloads"][args.workload]
    configs = [next(c for c in plan["configs"] if c["id"] == cid) for cid in args.config]
    device = configs[0]["device"]
    out, traces = args.out, args.trace_dir
    indices = first.placement_indices(args.placement, tp, plan["devices"][device]["gpus"])
    meter = first.Meter(indices, plan["sample_interval_s"])
    uuids = [m["uuid"] for m in meter.identities()]
    shm = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    probe_file = shm / f"tp-decode-probe-{os.getpid()}.ctl"
    control = ctl.Control.create(probe_file)
    os.environ.update(plan["common_env"])
    # A setting meant for one version (FLASH_ATTN for 0.6.4) must not reach the other from the pod's shell.
    for other in plan["versions"].values():
        for key in other["env"]:
            os.environ.pop(key, None)
    os.environ.update(plan["versions"][version]["env"])
    os.environ[PROBE_ENV] = str(probe_file)
    settings = engine_settings(plan, workload, version, tp, args.max_model_len, device)
    name = f"{version}-{args.workload}-tp{tp}-len{args.max_model_len}"
    engine_file = out / f".engine-{name}.json"
    details = {"version": version, "workload": args.workload, "tp": tp, "max_model_len": args.max_model_len,
               "placement": args.placement, "gpu_indices": indices, "gpu_uuids": uuids, "configs": args.config,
               "engine_args": settings, "started_utc": first._utc(), "config_details": {}}

    def write_details():
        engine_file.write_text(json.dumps(details, indent=2, sort_keys=True) + "\n")

    def fail_all(reason: str, remaining: list[dict]):
        for config in remaining:
            for trial in range(plan["warmup_trials"] + plan["trials"]):
                protocol.append_trial(out, _record(plan, config, trial, uuids, status="failed", error=reason))

    def finish(code: int = 0) -> int:
        details["finished_utc"] = first._utc()
        write_details()
        print(ENGINE_DONE, flush=True)
        try:
            control.close()
            probe_file.unlink()
        except OSError:
            pass
        return code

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
        details["vllm_version"], details["torch_version"] = vllm.__version__, torch.__version__
        blocks, block_size = kv_capacity(llm, version)
        details.update(kv_gpu_blocks=blocks, kv_block_size=block_size,
                       kv_capacity_tokens=None if blocks is None else blocks * block_size,
                       facts=engine_facts(llm, version))
    except Exception:
        error = traceback.format_exc()
        details["error"] = error
        print(f"the engine ({name}) failed to start:\n{error}", flush=True)
        fail_all("the vLLM engine failed to start:\n" + error, configs)
        return finish()

    vocab = llm.get_tokenizer().vocab_size
    sync = torch.cuda.synchronize if version == "v064" else (lambda: None)
    # The probe must run on the engine step and on every rank before anything is measured.
    try:
        check_prompt = first._prompts(plan["seed"], vocab, 1, 16)
        readings = [control.slots()]
        for tokens in (CHECK_TOKENS, 2 * CHECK_TOKENS):
            llm.generate(check_prompt, SamplingParams(max_tokens=tokens, **GREEDY), use_tqdm=False)
            readings.append(control.slots())
        problems = ctl.heartbeat_problems(readings[-1], control.registry(), VERSION_TAGS[version], tp)
        problems += replay_problems(slot_delta(readings[0], readings[1]), slot_delta(readings[1], readings[2]), tp)
    except Exception:
        problems = ["the probe check generation failed:\n" + traceback.format_exc()]
    try:
        info = on_workers(llm, version, "tp_probe_info")
        details["ranks"] = info
        if len(info) != tp:
            problems.append(f"{len(info)} ranks answered, expected {tp}")
        for rank, item in enumerate(info):
            reported = "GPU-" + str(item.get("cuda_uuid", "")).removeprefix("GPU-")
            if item.get("rank") != rank or rank >= len(uuids) or reported != uuids[rank]:
                problems.append(f"rank {rank}: CUDA UUID {item.get('cuda_uuid')} is not GPU {indices[rank]}")
            gate = item.get("launch_gate") or {}
            if not gate.get("ready"):
                problems.append(f"rank {rank}: the launch gate failed its self-test: {gate.get('error')}")
    except Exception:
        problems.append("the workers could not report probe details:\n" + traceback.format_exc())
    details["probe_registry"] = control.registry()
    details["probe_slots"] = {str(k): v for k, v in control.slots().items()}
    if problems:
        details["probe_problems"] = problems
        print(f"the probe check failed ({name}): " + "; ".join(p.splitlines()[0] for p in problems), flush=True)
        fail_all("the probe check failed: " + "; ".join(problems), configs)
        return finish()
    write_details()

    for config in configs:
        extra = details["config_details"].setdefault(config["id"], {})
        try:
            measure_config(plan, llm, version, config, control, meter, sync, vocab, uuids, out, traces, extra,
                           SamplingParams)
        except Exception:
            control.set_knobs(spans_on=0, driver_delay_ns=0, worker_delay_ns=0, gpu_sleep_cycles=0)
            extra["error"] = traceback.format_exc()
            print(f"{config['id']}: {extra['error'].strip().splitlines()[-1]}", flush=True)
        extra["cpu_benchmark"] = first.cpu_benchmark(plan["cpu_benchmark"]["loop_iterations"])
        write_details()
    # Profiles come after every configuration's timed trials and spans. In L1 (2026-12-12) every
    # configuration measured after a profile window in the same engine ran slower than the one
    # before it, so no measurement follows a profile now.
    for config in configs:
        extra = details["config_details"][config["id"]]
        if not config["profile"] or "error" in extra:
            continue
        try:
            profile_config(plan, llm, version, config, control, vocab, out, traces, SamplingParams)
        except Exception:
            extra["profile_error"] = traceback.format_exc()
            print(f"{config['id']} profile: {extra['profile_error'].strip().splitlines()[-1]}", flush=True)
        write_details()
    try:
        if version == "v064":
            llm.llm_engine.model_executor.shutdown()
    except Exception:
        pass
    return finish()


def check_outputs(config: dict, outputs, tokens: int, label: str) -> None:
    lengths = sorted({len(o.outputs[0].token_ids) for o in outputs})
    if len(outputs) != config["batch"] or lengths != [tokens]:
        raise RuntimeError(f"{label}: {len(outputs)} outputs of lengths {lengths}, expected "
                           f"{config['batch']} of {tokens}")


def timed_trial(plan, llm, version, config, meter, sync, prompts, params, record) -> dict:
    """One trial as in the first test: idle, repeated one-token generations, repeated full generations."""
    meter.start_sampling()
    try:
        pre = first._preemptions(llm) if version == "v064" else None
        with meter.phase(record, "idle", sync):
            time.sleep(plan["idle_seconds"])
        for phase_name, sampling in params.items():
            with meter.phase(record, phase_name, sync) as phase:
                count, start = 0, time.perf_counter()
                while True:
                    outputs = llm.generate(prompts, sampling, use_tqdm=False)
                    count += 1
                    check_outputs(config, outputs, sampling.max_tokens, phase_name)
                    if time.perf_counter() - start >= plan["phase_min_seconds"]:
                        break
                phase["units"] = count
                phase["output_tokens"] = sampling.max_tokens
                if phase_name == "generate" and version == "v064":
                    phase["request_itl_ms"] = first._request_itl_ms(outputs)
        post = first._preemptions(llm) if version == "v064" else None
        record["preemptions"] = None if pre is None or post is None else post - pre
        if record["preemptions"]:
            raise RuntimeError(f"the scheduler preempted {record['preemptions']} requests")
    except Exception:
        record.update(status="failed", error=traceback.format_exc())
    record["samples"] = meter.stop_sampling()
    return record


def measure_config(plan, llm, version, config, control, meter, sync, vocab, uuids, out, traces, extra,
                   SamplingParams) -> None:
    probe = plan["probe"]
    control.set_knobs(spans_on=0, driver_delay_ns=0, worker_delay_ns=0, gpu_sleep_cycles=0)
    # vLLM 0.35.0 reports no preemptions to this process, so its cache must fit every request at full length.
    needed = config["batch"] * (config["max_model_len"] if version == "v035"
                                else config["prompt_tokens"] + config["output_tokens"])
    blocks, block_size = kv_capacity(llm, version)
    capacity = None if blocks is None else blocks * block_size
    extra.update(kv_needed_tokens=needed, kv_capacity_tokens=capacity)
    if capacity is None or capacity < needed:
        reason = f"KV cache has {capacity} tokens, the check needs {needed}"
        for trial in range(plan["warmup_trials"] + plan["trials"]):
            protocol.append_trial(out, _record(plan, config, trial, uuids, status="failed", error=reason))
        extra["error"] = reason
        return
    cycles = 0
    if config["knob"]["kind"] == "gpu_sleep":
        trial_cycles = probe["sleep_calibration_cycles"]
        first_pass = on_workers(llm, version, "tp_probe_sleep_calibrate", trial_cycles,
                                probe["sleep_calibration_repeats"])
        per_cycle = statistics.median(r["median_ms"] for r in first_pass) / trial_cycles
        cycles = int(round(probe["sleep_target_ms"] / per_cycle))
        second = on_workers(llm, version, "tp_probe_sleep_calibrate", cycles, probe["sleep_calibration_repeats"])
        extra["sleep_cycles"] = cycles
        extra["sleep_ms_by_rank"] = [r["median_ms"] for r in second]
        extra["sleep_ms"] = statistics.median(r["median_ms"] for r in second)
    knobs = knob_values(config, cycles)
    extra["knobs"] = knobs
    prompts = first._prompts(plan["seed"], vocab, config["batch"], config["prompt_tokens"])
    full = SamplingParams(max_tokens=config["output_tokens"], **GREEDY)
    params = {"prefill": SamplingParams(max_tokens=1, **GREEDY), "generate": full}

    def check(outputs, tokens, label):
        check_outputs(config, outputs, tokens, label)

    # 1-2. Timed trials with the knob set.
    before = control.slots()
    control.set_knobs(**knobs)
    for trial in range(plan["warmup_trials"] + plan["trials"]):
        record = timed_trial(plan, llm, version, config, meter, sync, prompts, params,
                             _record(plan, config, trial, uuids))
        protocol.append_trial(out, record)
        last = (record["error"] or "").strip().splitlines()[-1:] or [""]
        print(f"{config['id']} trial {trial}: {record['status']} {last[0][:200]}".rstrip(), flush=True)
    # 3. The knob acted where it should, and only there.
    delta = slot_delta(before, control.slots())
    extra["probe_delta"] = {str(k): v for k, v in delta.items()}
    extra["knob_problems"] = knob_problems(config, delta)

    # 4. Span generations, knob still set.
    capacity_steps = config["output_tokens"] + 16
    on_workers(llm, version, "tp_probe_arm", capacity_steps)
    raw = []
    with open(out / SPANS_FILE, "a") as spans_out:
        for generation in range(probe["span_generations"]):
            # The client's step for this same generation, timed as in a trial: less a one-token generation.
            began = time.perf_counter()
            outputs = llm.generate(prompts, params["prefill"], use_tqdm=False)
            prefill_s = time.perf_counter() - began
            check(outputs, 1, "span prefill")
            start = control.slots()
            control.set_knobs(spans_on=1, generation=generation)
            try:
                began = time.perf_counter()
                outputs = llm.generate(prompts, full, use_tqdm=False)
                full_s = time.perf_counter() - began
                check(outputs, config["output_tokens"], "span generation")
            finally:
                control.set_knobs(spans_on=0)
            ranks = on_workers(llm, version, "tp_probe_collect")
            raw.append(ranks)
            summary = span_summary(ranks, config["output_tokens"])
            trouble = probe_trouble(start, control.slots())
            summary.update(trouble)
            summary["client_ms"] = 1000.0 * (full_s - prefill_s) / (config["output_tokens"] - 1)
            if any(trouble.values()) and "error" not in summary:
                summary["error"] = "the probe counted errors or ring overflows in this generation"
            spans_out.write(json.dumps({"config_id": config["id"], "generation": generation, **summary},
                                       sort_keys=True, separators=(",", ":")) + "\n")
    control.set_knobs(driver_delay_ns=0, worker_delay_ns=0, gpu_sleep_cycles=0)
    target = traces / "spans" / f"{config['id']}.json.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(target, "wt") as handle:
        json.dump(raw, handle, separators=(",", ":"))


def profile_config(plan, llm, version, config, control, vocab, out, traces, SamplingParams) -> None:
    """5. One profile window, every knob cleared, after the engine's other measurements."""
    probe = plan["probe"]
    control.set_knobs(spans_on=0, driver_delay_ns=0, worker_delay_ns=0, gpu_sleep_cycles=0)
    prompts = first._prompts(plan["seed"], vocab, config["batch"], config["prompt_tokens"])
    full = SamplingParams(max_tokens=config["output_tokens"], **GREEDY)
    start = profile_window(config, probe["profile_steps"])
    where = traces / "profiles" / config["id"]
    where.mkdir(parents=True, exist_ok=True)
    entry = {"config_id": config["id"], "first_step": start, "steps": probe["profile_steps"]}
    try:
        on_workers(llm, version, "tp_probe_profile_arm", start, probe["profile_steps"], str(where))
        before = control.slots()
        t0 = time.perf_counter()
        check_outputs(config, llm.generate(prompts, full, use_tqdm=False), config["output_tokens"],
                      "profile generation")
        entry["generation_seconds"] = time.perf_counter() - t0
        entry.update(probe_trouble(before, control.slots()))
        results = on_workers(llm, version, "tp_probe_profile_finish")
        entry["ranks"] = results
        errors = [r for r in results if "error" in r]
        if errors:
            entry["error"] = errors
        elif entry["probe_errors"] or entry["probe_overflow"]:
            entry["error"] = "the probe counted errors or ring overflows in this generation"
        else:
            entry["summary"] = profile_summary.summarize([Path(r["path"]) for r in results])
    except Exception:
        entry["error"] = traceback.format_exc()
    with open(out / PROFILES_FILE, "a") as handle:
        handle.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")


# --------------------------------------------------------------------------- parent


def _env_packages(python: str) -> dict:
    code = ("import importlib.metadata as m, json; print(json.dumps({d.metadata['Name']: d.version "
            "for d in m.distributions() if d.metadata['Name']}))")
    try:
        return json.loads(subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=300,
                                         check=True).stdout)
    except Exception as error:
        return {"error": repr(error)}


def measure(args) -> int:
    plan = load_plan(args.plan)
    pod = plan["pod_types"][args.pod_type]
    device = plan["devices"][pod["device"]]
    pythons = dict(item.split("=", 1) for item in args.python)
    engines = engine_plan(plan, args.pod_type, args.run, args.config)
    if not engines:
        raise SystemExit("no configurations for this pod type")
    versions = [v for v in pod["versions"] if any(e["version"] == v for e in engines)]
    missing = [v for v in versions if v not in pythons]
    if missing:
        raise SystemExit(f"no --python for {missing}")
    out, traces = args.out, args.trace_dir
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; give each run a new directory")
    out.mkdir(parents=True, exist_ok=True)
    traces.mkdir(parents=True, exist_ok=True)
    order, placement = schedule(args.run)
    meter = first.Meter(list(range(device["gpus"])), plan["sample_interval_s"])
    try:
        count = meter.nvml.nvmlDeviceGetCount()
    except Exception:
        count = None
    gpus = meter.identities()
    header = {
        "pod_type": args.pod_type, "run": args.run, "order": order, "placement": placement, "gpus": gpus,
        "gpu_count": count, "plan_sha256": protocol.sha256_file(args.plan),
        "harness_sha256": {k: protocol.sha256_file(p) for k, p in HARNESS.items()},
        "environment": first.environment(), "packages_by_version": {v: _env_packages(pythons[v]) for v in versions},
        "started_utc": first._utc(), "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "engine_plan": engines, "configs": [cid for e in engines for cid in e["configs"]],
    }
    problems = [f"GPU {i}: {p}" for i, g in enumerate(gpus) for p in protocol.device_problems(g, device["expected_name"])]
    if count != device["gpus"]:
        problems.append(f"the node has {count} GPUs, the plan expects {device['gpus']}")
    header["cpu_benchmark_start"] = first.cpu_benchmark(plan["cpu_benchmark"]["loop_iterations"])
    if args.expect_cpu and header["cpu_benchmark_start"]["cpu_model"] != args.expect_cpu:
        problems.append(f"CPU {header['cpu_benchmark_start']['cpu_model']!r}, expected {args.expect_cpu!r}")
    if problems:
        header["aborted"] = problems
        write_manifest(out, header)
        print("refusing to measure:", "; ".join(problems), file=sys.stderr)
        return 2
    sampler = start_sampler(pythons.get("v064", sys.executable), out / SAMPLER_FILE, plan["sampler"]["interval_s"])
    header["sampler_started_perf_s"] = time.perf_counter()
    try:
        header["counter_probe"] = meter.refresh_probe(plan["counter_probe_seconds"])
        boards = plan["boards"]
        e0, t0 = meter.energy_mj(), time.perf_counter()
        time.sleep(boards["idle_seconds"])
        e1, t1 = meter.energy_mj(), time.perf_counter()
        header["idle_w"] = [protocol.counter_delta_mj(a, b) / 1000.0 / (t1 - t0) for a, b in zip(e0, e1)]
        header["launch_gate"] = {v: launch_gate_check(pythons[v], device["gpus"]) for v in versions}
        failed = [f"{v}: the launch gate failed its self-test: {c['error']}"
                  for v, c in header["launch_gate"].items() if not c["ready"]]
        if failed:
            header["aborted"] = failed
            print("refusing to measure:", "; ".join(failed), file=sys.stderr)
            return 2
        header["bandwidth"] = {}
        for version in versions:
            result_file = out / f".bandwidth-{version}.json"
            run = first._run_child([pythons[version], str(HERE / "bandwidth.py"), "--plan", str(args.plan), "--out",
                                    str(result_file), "--gpus", str(device["gpus"])],
                                   first._child_env(list(range(device["gpus"]))), 30 * 60, None)
            header["bandwidth"][version] = (json.loads(result_file.read_text()) if result_file.exists()
                                            else {"error": run["output_tail"]})
            if result_file.exists():
                result_file.unlink()
            first._wait_for_free_memory(meter)
        header["collectives"] = collectives(plan, args, device, engines, pythons, meter, out)
        header["engines"] = []
        total = plan["warmup_trials"] + plan["trials"]
        for engine in engines:
            indices = first.placement_indices(placement, engine["tp"], device["gpus"])
            command = [pythons[engine["version"]], str(Path(__file__).resolve()), "--engine", "--plan",
                       str(args.plan), "--version", engine["version"], "--workload", engine["workload"], "--tp",
                       str(engine["tp"]), "--max-model-len", str(engine["max_model_len"]), "--placement", placement,
                       "--out", str(out), "--trace-dir", str(traces)]
            for cid in engine["configs"]:
                command += ["--config", cid]
            trials_path = out / TRIALS_FILE
            before = len(protocol.read_trials(trials_path)) if trials_path.exists() else 0
            run = first._run_child(command, first._child_env(indices), plan["engine_watchdog_minutes"] * 60,
                                   ENGINE_DONE)
            name = f"{engine['version']}-{engine['workload']}-tp{engine['tp']}-len{engine['max_model_len']}"
            engine_file = out / f".engine-{name}.json"
            details = json.loads(engine_file.read_text()) if engine_file.exists() else dict(engine)
            if engine_file.exists():
                engine_file.unlink()
            details["process"] = {k: v for k, v in run.items() if k != "kept"}
            details["gpu_memory_used_mb_after"] = first._wait_for_free_memory(meter)
            records = protocol.read_trials(trials_path) if trials_path.exists() else []
            done = {(r["config_id"], r["trial"]) for r in records[before:]}
            for cid in engine["configs"]:
                config = next(c for c in plan["configs"] if c["id"] == cid)
                for trial in range(total):
                    if (cid, trial) not in done:
                        reason = ("the engine process timed out" if run["timed_out"]
                                  else "the engine process ended early")
                        protocol.append_trial(out, _record(plan, config, trial, [gpus[i]["uuid"] for i in indices],
                                                           status="failed", error=f"{reason}:\n{run['output_tail']}"))
            header["engines"].append(details)
            write_manifest(out, header)
        header["cpu_benchmark_end"] = first.cpu_benchmark(plan["cpu_benchmark"]["loop_iterations"])
    finally:
        sampler.terminate()
        try:
            sampler.wait(timeout=30)
        except subprocess.TimeoutExpired:
            sampler.kill()
        header["finished_utc"] = first._utc()
        write_manifest(out, header)
    return 0


def launch_gate_check(python: str, gpus: int) -> dict:
    """The probe's launch-gate self-test on every GPU, in a child of its own before any engine.

    A stream wait that never opens then costs this child's time limit, and not one engine
    watchdog per engine.
    """
    from tp_decode_probe import runtime

    code = ("import json, sys, torch; sys.path.insert(0, sys.argv[1]); from tp_decode_probe import runtime; "
            "print(runtime.GATE_MARK + json.dumps(runtime.gate_check(torch)), flush=True)")
    run = first._run_child([python, "-c", code, str(HERE / "probe")], first._child_env(list(range(gpus))),
                           GATE_CHECK_S, None)
    for line in reversed(run["output_tail"].splitlines()):
        if line.startswith(runtime.GATE_MARK):
            try:
                return json.loads(line[len(runtime.GATE_MARK):])
            except ValueError:
                break
    how = "ran out of time" if run["timed_out"] else f"ended with exit code {run['exit_code']}"
    return {"ready": False, "error": f"the check {how}: {run['output_tail'][-300:]}", "gpus": []}


def start_sampler(python: str, path: Path, interval_s: float) -> subprocess.Popen:
    """The NVML clock and power sampler, in its own session so the engines' signals never reach it."""
    return subprocess.Popen([python, str(HERE / "sampler.py"), "--out", str(path), "--interval", str(interval_s)],
                            start_new_session=True)


def collectives(plan, args, device, engines, pythons, meter, out) -> dict:
    """The first test's collectives benchmark, in the vLLM 0.6.4 environment, for every TP degree above 1."""
    if "v064" not in pythons:
        return {}
    result = {}
    section = plan["collectives"]
    for workload_key in sorted({e["workload"] for e in engines}):
        workload = plan["workloads"][workload_key]
        degrees = sorted({e["tp"] for e in engines if e["workload"] == workload_key and e["tp"] > 1})
        hidden = first._config_value(workload, "hidden_size") if degrees else None
        for tp in degrees:
            indices = first.placement_indices(schedule(args.run)[1], tp, device["gpus"])
            result_file = out / f".collectives-{workload_key}-tp{tp}.json"
            command = [pythons["v064"], str(SCRIPTS / "tp_collectives.py"), "--tp", str(tp), "--hidden", str(hidden),
                       "--vocab", str(workload["vocab_size"]), "--batches", ",".join(str(b) for b in section["batches"]),
                       "--ops", str(section["ops_per_graph"]), "--warm", str(section["warm_replays"]),
                       "--timed", str(section["timed_replays"]), "--bus-bytes", str(section["bus_bandwidth_bytes"]),
                       "--out", str(result_file)]
            run = first._run_child(command, first._child_env(indices, {"NCCL_DEBUG": "INFO"}), 20 * 60, None,
                                   keep=first.NCCL_TRANSPORT)
            entry = {"nccl_transport": run["kept"], "run": {k: v for k, v in run.items() if k not in ("output_tail",
                                                                                                   "kept")}}
            if result_file.exists():
                entry.update(json.loads(result_file.read_text()))
                result_file.unlink()
            else:
                entry["error"] = run["output_tail"]
            result[f"{workload_key}:{tp}"] = entry
            first._wait_for_free_memory(meter)
    return result


def write_manifest(run_dir: Path, header: dict) -> Path:
    run_dir = Path(run_dir)
    # Hash and size of each file as it is now. A child killed later may append more lines; the
    # analysis then uses only the bytes recorded here.
    files, sizes = {}, {}
    for name in (TRIALS_FILE, SPANS_FILE, PROFILES_FILE, SAMPLER_FILE):
        path = run_dir / name
        data = path.read_bytes() if path.exists() else None
        files[name] = None if data is None else protocol.sha256_bytes(data)
        sizes[name] = None if data is None else len(data)
    records = protocol.read_trials(run_dir / TRIALS_FILE) if (run_dir / TRIALS_FILE).exists() else []
    trials = [{"line": i, "config_id": r["config_id"], "trial": r["trial"], "warmup": r["warmup"],
               "status": r["status"]} for i, r in enumerate(records)]
    manifest = {"schema": MANIFEST_SCHEMA, **header, "files_sha256": files, "files_bytes": sizes, "trials": trials}
    target = run_dir / "manifest.json"
    tmp = run_dir / ".manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    shutil.move(str(tmp), target)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--pod-type")
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--python", action="append", default=[], help="VERSION=PATH, one per vLLM version")
    parser.add_argument("--expect-cpu", help="refuse to measure on another CPU model")
    parser.add_argument("--config", action="append", default=[])
    parser.add_argument("--engine", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--version", choices=VERSIONS, help=argparse.SUPPRESS)
    parser.add_argument("--workload", help=argparse.SUPPRESS)
    parser.add_argument("--tp", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--max-model-len", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--placement", choices=("low", "high"), default="low", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.engine:
        return run_engine(args)
    if not args.pod_type:
        parser.error("--pod-type is required")
    return measure(args)


if __name__ == "__main__":
    raise SystemExit(main())
