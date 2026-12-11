"""Write paper/data/gpu-tp-followup/plan.json, the follow-up TP decode test's plan, and l1-plan.json.

    python paper/scripts/tp_followup/build_plan.py           # write plan.json and l1-plan.json
    python paper/scripts/tp_followup/build_plan.py --check   # fail if either file differs

l1-plan.json is the L1 rehearsal of section 8 of the design: one 2x H100 SXM pod, both
vLLM versions, Llama-3.1-8B at TP 1 and 2 and Llama-3.1-70B at TP 2, with every block
type. The TP 2 controls are the TP 8 set. It shows only gate pass or fail, and its
measurements never enter the results.

The configurations are generated here, so the four pod types, two vLLM versions and
five blocks cannot drift apart by hand. Model revisions and weight hashes are read
from the first test's plan.json, which is not changed.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
FIRST_PLAN = PAPER / "data" / "gpu-tp-decode" / "plan.json"
OUT = PAPER / "data" / "gpu-tp-followup" / "plan.json"
L1_OUT = OUT.parent / "l1-plan.json"
SCHEMA = "mlsysim-tp-followup-plan/1"

# (pod type, run order, device key, vLLM versions, blocks)
POD_TYPES = (
    ("H100-A", 1, "H100", ("v064", "v035"), ("host", "controls", "main70b", "anchor70b")),
    ("A100", 2, "A100", ("v064",), ("host", "controls")),
    ("H200", 3, "H200", ("v064",), ("host", "controls")),
    ("H100-B", 4, "H100", ("v064",), ("host", "controls", "main70b")),
)
SHORT = {"H100-A": "h100a", "H100-B": "h100b", "H200": "h200", "A100": "a100", "L1": "l1"}
MODEL_SHORT = {"llama31_8b": "llama31-8b", "llama31_70b": "llama31-70b"}
# Control configurations in run order, per TP degree. Each is batch 1 at 128/512.
CONTROLS = {
    1: (("drv0p5", "driver_delay", 0.5), ("drv1p0", "driver_delay", 1.0), ("again", "none", 0.0),
        ("sleep", "gpu_sleep", None)),
    8: (("drv0p5", "driver_delay", 0.5), ("drv1p0", "driver_delay", 1.0), ("again", "none", 0.0),
        ("wrk1p0", "worker_delay", 1.0), ("sleep", "gpu_sleep", None)),
}
ANCHOR_LENGTHS = ((200, 200), (1000, 1000))


def config(pod: str, device: str, version: str, workload: str, tp: int, batch: int, prompt: int, output: int,
           max_model_len: int, block: str, tag: str, kind: str, ms: float | None, profile: bool) -> dict:
    cid = (f"{SHORT[pod]}-{version}-{MODEL_SHORT[workload]}-tp{tp}-b{batch}-{prompt}x{output}-{tag}")
    return {"id": cid, "pod_type": pod, "device": device, "version": version, "workload": workload, "tp": tp,
            "arm": "default", "batch": batch, "prompt_tokens": prompt, "output_tokens": output,
            "max_model_len": max_model_len, "block": block, "knob": {"kind": kind, "ms": ms}, "profile": profile}


def configs() -> list[dict]:
    out = []
    for pod, _, device, versions, blocks in POD_TYPES:
        for version in versions:
            if "host" in blocks:
                for tp in (1, 2, 4, 8):
                    for batch in (1, 64):
                        out.append(config(pod, device, version, "llama31_8b", tp, batch, 128, 512, 1024, "host",
                                          "base", "none", 0.0, True))
            if "controls" in blocks:
                for tp, items in CONTROLS.items():
                    for tag, kind, ms in items:
                        out.append(config(pod, device, version, "llama31_8b", tp, 1, 128, 512, 1024, "controls",
                                          tag, kind, ms, False))
            if "main70b" in blocks:
                for tp in (2, 4, 8):
                    out.append(config(pod, device, version, "llama31_70b", tp, 1, 128, 512, 1024, "main70b",
                                      "base", "none", 0.0, True))
            if "anchor70b" in blocks:
                for prompt, output in ANCHOR_LENGTHS:
                    out.append(config(pod, device, version, "llama31_70b", 4, 1, prompt, output, 2048,
                                      "anchor70b", "base", "none", 0.0, True))
    return out


def workloads(first: dict) -> dict:
    out = {}
    for key in ("llama31_8b", "llama31_70b"):
        workload = copy.deepcopy(first["workloads"][key])
        engine = workload.pop("vllm")
        # swap_space exists only in vLLM 0.6.4 and moves to that version's engine arguments.
        engine.pop("swap_space")
        engine.pop("max_model_len")  # set per engine: 1024, or 2048 for the anchors
        workload["engine"] = ("vLLM offline engine (LLM.generate), tensor parallel over k GPUs of one node with the "
                              "multiprocessing executor (TP = 1 in one engine process), CUDA graphs for decode, "
                              "greedy, ignore_eos, random prompt tokens, all requests of a batch submitted together")
        workload["vllm"] = engine
        workload.pop("attention_backend")
        out[key] = workload
    return out


def l1_configs() -> list[dict]:
    out = []
    for version in ("v064", "v035"):
        for tp in (1, 2):
            for batch in (1, 64):
                out.append(config("L1", "H100", version, "llama31_8b", tp, batch, 128, 512, 1024, "host", "base",
                                  "none", 0.0, True))
        for tp, items in ((1, CONTROLS[1]), (2, CONTROLS[8])):
            for tag, kind, ms in items:
                out.append(config("L1", "H100", version, "llama31_8b", tp, 1, 128, 512, 1024, "controls", tag, kind,
                                  ms, False))
        out.append(config("L1", "H100", version, "llama31_70b", 2, 1, 128, 512, 1024, "main70b", "base", "none",
                          0.0, True))
        for prompt, output in ANCHOR_LENGTHS:
            out.append(config("L1", "H100", version, "llama31_70b", 2, 1, prompt, output, 2048, "anchor70b", "base",
                              "none", 0.0, True))
    return out


def build_l1() -> dict:
    plan = build()
    plan["design"] = ("L1 rehearsal of the follow-up TP decode test (design section 8). It prints only gate pass or "
                      "fail, and its measurements never enter the results.")
    plan["repeats"] = 1
    plan["devices"] = {"H100": {**plan["devices"]["H100"], "gpus": 2}}
    plan["pod_types"] = {"L1": {"order": 1, "device": "H100", "versions": ["v064", "v035"],
                                "blocks": ["host", "controls", "main70b", "anchor70b"]}}
    plan["hosts"] = {"L1": {}, "H100-A": plan["hosts"]["H100-A"],
                     "filters": {**plan["hosts"]["filters"], "gpus": 2}}
    plan["configs"] = l1_configs()
    return plan


def build() -> dict:
    first = json.loads(FIRST_PLAN.read_text())
    return {
        "schema": SCHEMA,
        "declared": None,
        "design": ("Follow-up of the TP decode test in paper/data/gpu-tp-decode/. README.md next to this file gives "
                   "the questions, measurements and decision rules. Nothing here changes the first test."),
        "seed": first["seed"],
        "trials": first["trials"],
        "warmup_trials": first["warmup_trials"],
        "repeats": 2,
        "idle_seconds": first["idle_seconds"],
        "phase_min_seconds": first["phase_min_seconds"],
        "sample_interval_s": first["sample_interval_s"],
        "counter_probe_seconds": first["counter_probe_seconds"],
        "engine_watchdog_minutes": 60,
        "boards": first["boards"],
        "cpu_benchmark": first["cpu_benchmark"],
        "collectives": first["collectives"],
        "bandwidth": {
            "repeats": 20, "copy_bytes": 8 * 2**30, "gemm_batches": [1, 64], "rotate_bytes": 1024 * 2**20,
            "note": ("On every GPU before the first engine: an fp16 GEMM for each layer weight shape of each model "
                     "at each TP degree, at the declared batches, rotating over enough weight copies to exceed "
                     "the L2 cache; a device-to-device copy; and the first test's sum() read check."),
        },
        "sampler": {"interval_s": 0.1,
                    "note": "A separate process reads power, SM clock, memory clock and clock event reasons."},
        "versions": {
            "v064": {"vllm": "0.6.4.post1", "lock": "requirements-v064.txt",
                     "engine_args": {"swap_space": 0}, "env": {"VLLM_ATTENTION_BACKEND": "FLASH_ATTN"},
                     "note": "The first test's environment and attention backend (FLASH_ATTN, its default here)."},
            "v035": {"vllm": "0.35.0", "lock": "requirements-v035.txt", "engine_args": {}, "env": {},
                     "note": "Default attention backend and AllReduce path, read back and recorded."},
        },
        "common_env": {"VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
        "devices": {key: {k: v for k, v in first["devices"][key].items() if k != "modal_gpu"}
                    for key in ("H100", "H200", "A100")},
        "pod_types": {
            pod: {"order": order, "device": device, "versions": list(versions), "blocks": list(blocks)}
            for pod, order, device, versions, blocks in POD_TYPES
        },
        "hosts": {
            "H100-A": {"cpu_models": ["Intel(R) Xeon(R) Platinum 8462Y+"], "cpu_loop_reference_s": 0.51,
                       "machines": [160308, 160176]},
            "A100": {"cpu_models": ["AMD EPYC 7742 64-Core Processor"]},
            "H200": {"cpu_models": ["INTEL(R) XEON(R) PLATINUM 8568Y+"]},
            "H100-B": {"cpu_rule": ("the cheapest 8x H100 SXM offer that passes the filters with an AMD CPU, else an "
                                    "Intel CPU of another generation than the 8462Y+, else any other CPU model")},
            "filters": {"min_cuda": 13.0, "min_download_mbps": 1000, "gpus": 8},
        },
        "workloads": workloads(first),
        "probe": {
            "span_generations": 10, "profile_steps": 64,
            "sleep_target_ms": 1.0, "sleep_calibration_cycles": 1_000_000, "sleep_calibration_repeats": 20,
            "note": ("Spans, profiles and the GPU-sleep calibration never run during a timed trial. Knobs are set in "
                     "the control file and change without restarting the engine."),
        },
        "rules": {
            "bootstrap": 2000, "t_gate": 0.01, "recovery_delay_ms": 1.0, "recovery_tolerance": 0.10,
            "sleep_h_tolerance_ms": 0.1, "level_tolerance": 0.05, "share_threshold": 0.5,
            "f2_reference_ms": 11.50, "f2_tolerance": 0.03, "f2_config": "h100a-v064-llama31-70b-tp8-b1-128x512-base",
            "profile_fidelity": 0.10, "min_good_trials": 4, "min_span_generations": 8,
        },
        "nim_anchors": [
            {"model": "Llama-3.3-70B-Instruct", "engine": "NIM 1.5.0", "precision": "fp16", "tp": 4,
             "prompt_tokens": 200, "output_tokens": 200, "itl_ms": 19.11},
            {"model": "Llama-3.3-70B-Instruct", "engine": "NIM 1.8.0", "precision": "bf16", "tp": 4,
             "prompt_tokens": 1000, "output_tokens": 1000, "itl_ms": 15.49},
        ],
        "configs": configs(),
    }


def render(plan: dict) -> str:
    return json.dumps(plan, indent=2) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--l1-out", type=Path, default=L1_OUT)
    args = parser.parse_args(argv)
    code = 0
    for path, text in ((args.out, render(build())), (args.l1_out, render(build_l1()))):
        if args.check:
            if not path.exists() or path.read_text() != text:
                print(f"{path} does not match build_plan.py", file=sys.stderr)
                code = 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote {path} ({len(json.loads(text)['configs'])} configurations)")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
