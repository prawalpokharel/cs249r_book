#!/usr/bin/env python3
"""The L1-only checks of the follow-up TP decode test (design section 8).

    python l1_checks.py --plan l1-plan.json --out RUN_DIR --python v064=PY --python v035=PY

Runs on the L1 pod after measure.py, into the same RUN_DIR. For each vLLM version and
TP degree it takes the Llama-3.1-8B batch-1 128/512 configuration and starts four
engines in the order on, off, off, on: the probe plugin loaded as in the declared
runs, or no plugin at all (``VLLM_PLUGINS=""``). In every engine the timed trials
alternate between the clock sampler running and not running, so both comparisons use
the same engines. Engines with the plugin then run the span generations and record
the probe's step counters around each one. On vLLM 0.35.0 one more engine per degree
switches on vLLM's own iteration timer (``enable_logging_iteration_details`` with
stats logging) and runs only the span generations, so its per-step GPU times sit next
to the plugin's spans.

Outputs in RUN_DIR: ``l1-checks.jsonl`` (the first test's trial records, with engine,
plugin and sampler fields), ``l1-spans.jsonl`` (one line per span generation) and
``l1-engines.json``. Nothing about the measurements is printed. l1_gates.py turns
these files into gate pass or fail.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure  # noqa: E402  (also puts the first test's harness and the probe on the path)

first, ctl = measure.first, measure.ctl
TRIALS_FILE, SPANS_FILE, ENGINES_FILE = "l1-checks.jsonl", "l1-spans.jsonl", "l1-engines.json"
CHECK_TRIALS = 8  # after one warm-up trial: four with the sampler running and four without
PLUGIN_ORDER = ("on", "off", "off", "on")


def check_config(plan: dict, pod_type: str, version: str, tp: int) -> dict:
    return next(c for c in plan["configs"] if c["pod_type"] == pod_type and c["version"] == version
                and c["workload"] == "llama31_8b" and c["tp"] == tp and c["batch"] == 1 and c["block"] == "host")


def check_engines(plan: dict, pod_type: str) -> list[dict]:
    """The engines in run order: per version and degree, on, off, off, on, then the timer engine on 0.35.0."""
    engines = []
    for version in plan["pod_types"][pod_type]["versions"]:
        for tp in sorted({c["tp"] for c in plan["configs"] if c["pod_type"] == pod_type
                          and c["workload"] == "llama31_8b"}):
            config = check_config(plan, pod_type, version, tp)
            variants = [(p, False) for p in PLUGIN_ORDER] + ([("on", True)] if version == "v035" else [])
            for index, (plugin, timer) in enumerate(variants):
                label = f"{version}-tp{tp}-{index}-plugin-{plugin}" + ("-timer" if timer else "")
                engines.append({"label": label, "version": version, "tp": tp, "config": config["id"],
                                "plugin": plugin, "timer": timer})
    return engines


def sampler_on(trial: int, warmup_trials: int) -> bool:
    """After the warm-up, timed trials alternate: sampler running, then not."""
    return trial >= warmup_trials and (trial - warmup_trials) % 2 == 0


def timer_generations(records: list[dict]) -> list[dict]:
    """vLLM's iterations per generation, split at each prefill: their count and the decode-step times."""
    groups = []
    for r in sorted(records, key=lambda r: r["iteration_index"]):
        if r["is_dummy"]:
            continue
        if r["num_ctx_tokens"] > 0:
            groups.append({"iterations": 0, "decode_ms": []})
        if groups:
            groups[-1]["iterations"] += 1
            if r["num_ctx_tokens"] == 0 and r["elapsed_ms"] is not None:
                groups[-1]["decode_ms"].append(r["elapsed_ms"])
    return groups


def rank0_entry_to_end(ranks: list[dict]) -> list[float]:
    """The plugin's rank-0 step-start to step-end times over decode steps (E to Z)."""
    steps = next((r["steps"] for r in ranks if r["rank"] == 0), [])
    return [s[3] - s[0] for s in steps if s[4] == 1 and s[0] is not None and s[3] is not None]


# --------------------------------------------------------------------------- engine child


def run_check_engine(args) -> int:
    plan = measure.load_plan(args.plan)
    config = next(c for c in plan["configs"] if c["id"] == args.config)
    workload = plan["workloads"][config["workload"]]
    version, tp = config["version"], config["tp"]
    indices = first.placement_indices(args.placement, tp, plan["devices"][config["device"]]["gpus"])
    meter = first.Meter(indices, plan["sample_interval_s"])
    uuids = [m["uuid"] for m in meter.identities()]
    out = args.out
    os.environ.update(plan["common_env"])
    for other in plan["versions"].values():
        for key in other["env"]:
            os.environ.pop(key, None)
    os.environ.update(plan["versions"][version]["env"])
    control, probe_file = None, None
    if args.plugin == "on":
        shm = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
        probe_file = shm / f"tp-decode-probe-{os.getpid()}.ctl"
        control = ctl.Control.create(probe_file)
        os.environ[measure.PROBE_ENV] = str(probe_file)
    else:
        os.environ["VLLM_PLUGINS"] = ""  # the parent sets it too, before this process starts
        os.environ.pop(measure.PROBE_ENV, None)
    settings = measure.engine_settings(plan, workload, version, tp, config["max_model_len"], config["device"])
    if args.timer:
        settings.update(enable_logging_iteration_details=True, disable_log_stats=False)
    engine = {"label": args.label, "config": config["id"], "plugin": args.plugin, "timer": args.timer,
              "gpu_indices": indices, "engine_args": settings, "started_utc": first._utc()}

    def finish() -> int:
        engine["finished_utc"] = first._utc()
        (out / f".l1-engine-{args.label}.json").write_text(json.dumps(engine, indent=1, sort_keys=True) + "\n")
        print(measure.ENGINE_DONE, flush=True)
        if control is not None:
            control.close()
            probe_file.unlink(missing_ok=True)
        return 0

    try:
        import torch
        import vllm
        from vllm import SamplingParams

        dtype = {"fp16": "float16", "bf16": "bfloat16"}[workload["precision"]]
        llm = vllm.LLM(model=workload["hf_model"], revision=workload["hf_revision"],
                       tokenizer_revision=workload["hf_revision"], dtype=dtype, seed=plan["seed"],
                       tensor_parallel_size=tp, **settings)
        engine["vllm_version"] = vllm.__version__
    except Exception:
        engine["error"] = traceback.format_exc()
        return finish()
    try:
        checks(plan, llm, torch, SamplingParams, version, config, control, meter, uuids, out, args, engine)
    except Exception:
        engine["error"] = traceback.format_exc()
    return finish()


def checks(plan, llm, torch, SamplingParams, version, config, control, meter, uuids, out, args, engine) -> None:
    tp = config["tp"]
    vocab = llm.get_tokenizer().vocab_size
    sync = torch.cuda.synchronize if version == "v064" else (lambda: None)
    llm.generate(first._prompts(plan["seed"], vocab, 1, 16),
                 SamplingParams(max_tokens=measure.CHECK_TOKENS, **measure.GREEDY), use_tqdm=False)
    if control is not None:
        engine["probe_problems"] = ctl.heartbeat_problems(control.slots(), control.registry(),
                                                          measure.VERSION_TAGS[version], tp)
    # The probe imports its runtime only when it finds its control file. On 0.6.4 rank 0 runs in this
    # process. On 0.35.0 this checks the front end, which loads general plugins too.
    engine["probe_active_in_front_end"] = "tp_decode_probe.runtime" in sys.modules
    prompts = first._prompts(plan["seed"], vocab, config["batch"], config["prompt_tokens"])
    full = SamplingParams(max_tokens=config["output_tokens"], **measure.GREEDY)
    params = {"prefill": SamplingParams(max_tokens=1, **measure.GREEDY), "generate": full}
    trials = 0 if args.timer else plan["warmup_trials"] + CHECK_TRIALS  # the timer engine only times spans
    for trial in range(trials):
        record = measure._record(plan, config, trial, uuids)
        record.update(engine=args.label, plugin=args.plugin, timer=args.timer,
                      sampler=sampler_on(trial, plan["warmup_trials"]))
        sampler = (start_trial_sampler(out / f"l1-sampler-{args.label}-t{trial}.csv.gz",
                                       plan["sampler"]["interval_s"]) if record["sampler"] else None)
        try:
            measure.timed_trial(plan, llm, version, config, meter, sync, prompts, params, record)
        finally:
            if sampler is not None:
                stop_sampler(sampler)
        _append(out / TRIALS_FILE, record)  # never trials.jsonl, which is measure.py's
    if control is not None and not engine.get("probe_problems"):
        span_generations(plan, llm, version, config, control, prompts, full, out, args, engine)


def start_trial_sampler(path: Path, interval_s: float) -> subprocess.Popen:
    """The NVML sampler for one trial, in this engine's process group, so a watchdog that kills the engine
    kills it too (measure.start_sampler gives the run's sampler a session of its own)."""
    return subprocess.Popen([sys.executable, str(measure.HERE / "sampler.py"), "--out", str(path),
                             "--interval", str(interval_s)])


def stop_sampler(sampler) -> None:
    sampler.terminate()
    try:
        sampler.wait(timeout=30)
    except subprocess.TimeoutExpired:
        sampler.kill()
        sampler.wait()


def _append(path: Path, record: dict) -> None:
    with open(path, "a") as handle:
        handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


def span_generations(plan, llm, version, config, control, prompts, full, out, args, engine) -> None:
    """The declared span generations, with the probe's counters read around each, and vLLM's timer if on."""
    captured = []
    if args.timer:
        processor = llm.llm_engine.output_processor
        original = processor.update_scheduler_stats

        def capture(stats):
            for r in (getattr(stats, "iteration_records", None) or []) if stats is not None else []:
                captured.append({"iteration_index": r.iteration_index, "num_ctx_tokens": r.num_ctx_tokens,
                                 "num_generation_tokens": r.num_generation_tokens, "elapsed_ms": r.elapsed_ms,
                                 "is_dummy": r.is_dummy})
            return original(stats)
        processor.update_scheduler_stats = capture
    measure.on_workers(llm, version, "tp_probe_arm", config["output_tokens"] + 16)
    lines = []
    for generation in range(plan["probe"]["span_generations"]):
        before = control.slots()
        control.set_knobs(spans_on=1, generation=generation)
        try:
            measure.check_outputs(config, llm.generate(prompts, full, use_tqdm=False), config["output_tokens"],
                                  "span generation")
        finally:
            control.set_knobs(spans_on=0)
        after = control.slots()
        delta = measure.slot_delta(before, after)
        ranks = measure.on_workers(llm, version, "tp_probe_collect")
        lines.append({"engine": args.label, "version": version, "tp": config["tp"], "generation": generation,
                      "engine_steps": (delta.get(0) or {}).get("steps"),
                      "worker_steps": [(delta.get(ctl.worker_slot(r)) or {}).get("steps") for r in range(config["tp"])],
                      "span_steps": [len(next((x["steps"] for x in ranks if x["rank"] == r), []))
                                     for r in range(config["tp"])],
                      "rank0_entry_to_end_ms": rank0_entry_to_end(ranks),
                      "summary": measure.span_summary(ranks, config["output_tokens"]),
                      **measure.probe_trouble(before, after)})
    if args.timer:
        # The last timings reach this process only when the engine steps again.
        llm.generate(prompts[:1], type(full)(max_tokens=2, **measure.GREEDY), use_tqdm=False)
        for line, group in zip(lines, timer_generations(captured)):
            line["timer_iterations"], line["timer_ms"] = group["iterations"], group["decode_ms"]
        engine["timer_records"] = len(captured)
    with open(out / SPANS_FILE, "a") as handle:
        for line in lines:
            handle.write(json.dumps(line, sort_keys=True, separators=(",", ":")) + "\n")


# --------------------------------------------------------------------------- parent


def run_checks(args) -> int:
    plan = measure.load_plan(args.plan)
    pod_type = next(iter(plan["pod_types"]))
    gpus = plan["devices"][plan["pod_types"][pod_type]["device"]]["gpus"]
    pythons = dict(item.split("=", 1) for item in args.python)
    meter = first.Meter(list(range(gpus)), plan["sample_interval_s"])
    placement = measure.schedule(1)[1]
    engines = []
    for engine in check_engines(plan, pod_type):
        indices = first.placement_indices(placement, engine["tp"], gpus)
        command = [pythons[engine["version"]], str(Path(__file__).resolve()), "--engine", "--plan", str(args.plan),
                   "--out", str(args.out), "--label", engine["label"], "--config", engine["config"],
                   "--plugin", engine["plugin"], "--placement", placement] + (["--timer"] if engine["timer"] else [])
        extra = {"VLLM_PLUGINS": ""} if engine["plugin"] == "off" else None
        started = time.time()
        run = first._run_child(command, first._child_env(indices, extra), plan["engine_watchdog_minutes"] * 60,
                               measure.ENGINE_DONE)
        detail_file = args.out / f".l1-engine-{engine['label']}.json"
        details = json.loads(detail_file.read_text()) if detail_file.exists() else dict(engine)
        detail_file.unlink(missing_ok=True)
        details["process"] = {k: v for k, v in run.items() if k != "kept"}
        details["wall_seconds"] = time.time() - started
        details["gpu_memory_used_mb_after"] = first._wait_for_free_memory(meter)
        engines.append(details)
        (args.out / ENGINES_FILE).write_text(json.dumps(engines, indent=1, sort_keys=True) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--python", action="append", default=[], help="VERSION=PATH, one per vLLM version")
    parser.add_argument("--engine", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--label", help=argparse.SUPPRESS)
    parser.add_argument("--config", help=argparse.SUPPRESS)
    parser.add_argument("--plugin", choices=("on", "off"), help=argparse.SUPPRESS)
    parser.add_argument("--timer", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--placement", choices=("low", "high"), default="low", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    return run_check_engine(args) if args.engine else run_checks(args)


if __name__ == "__main__":
    raise SystemExit(main())
