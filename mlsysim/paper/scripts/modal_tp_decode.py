"""Run measure_tp_decode.py on Modal: one 8-GPU container per (device, model, repeat).

The measurement does not depend on Modal; the runner works on any node with
several NVIDIA GPUs. Requirements: ``pip install modal`` (tested with 1.6.4) and
``modal setup``. The plan's weights come from ungated repositories, so no Hugging
Face token is needed.

    modal run paper/scripts/modal_tp_decode.py                  # every container of plan.json
    modal run paper/scripts/modal_tp_decode.py --pilot          # pilot-plan.json, into pilot-runs/
    modal run paper/scripts/modal_tp_decode.py --devices H100 --workloads llama31_8b --repeats 1

Each container measures one model on one device type with all of its TP degrees
and arms. Repeats 1 to 4 of a (device, model) use (order, placement) = (up, low),
(down, high), (down, low), (up, high): "down" reverses the order of TP degrees,
arms, and batches. "Low" puts TP = k on GPUs 0..k-1 and "high" on GPUs 8-k..7.
``repeats_overrides`` in the plan gives some cells more containers.
Runs are written to ``paper/data/gpu-tp-decode/runs/<run>/`` (``pilot-runs/`` for
the pilot). Each run also saves its files, its runner's exit code, and its raw
profiler traces in the volume under ``tp-decode-results/<run>/``; if the local
client loses its connection, copy a run with
``modal volume get mlsysim-hf-cache tp-decode-results/<run> paper/data/gpu-tp-decode/runs/``.

A CPU-only container first downloads the pinned weights into the volume (a no-op
once they are there) and checks every shard against the plan's SHA-256. It keeps
the verified sizes and hashes next to the snapshot, so a later launch re-hashes
only files whose size changed. GPU containers then read the weights offline
(``HF_HUB_OFFLINE=1``).

GPU strings below must equal ``devices.<key>.modal_gpu`` in the plan (a test
checks this). ``H100!`` stops Modal from substituting an H200 for an H100 request.
The runner also refuses to measure unless all 8 GPUs report the plan's name.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "gpu-tp-decode"
REMOTE = "/root/tp-decode"
CACHE = "/cache"
RESULTS = f"{CACHE}/tp-decode-results"
HARNESS = ("measure_tp_decode.py", "tp_collectives.py", "tp_profile.py", "gpu_energy_protocol.py")
PLANS = ("plan.json", "pilot-plan.json")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        # vllm 0.6.4.post1 requires exactly this torch and torchvision.
        "vllm==0.6.4.post1",
        "torch==2.5.1",
        "torchvision==0.20.1",
        "transformers==4.46.3",
        "nvidia-ml-py==12.560.30",
    )
    .env({"HF_HOME": f"{CACHE}/huggingface"})
)
for name in HARNESS:
    image = image.add_local_file(HERE / name, f"{REMOTE}/{name}")
for name in PLANS:
    image = image.add_local_file(DATA / name, f"{REMOTE}/{name}")
app = modal.App("mlsysim-tp-decode", image=image)
cache = modal.Volume.from_name("mlsysim-hf-cache", create_if_missing=True)
GPU_OPTIONS = dict(
    timeout=5 * 3600,
    # One run per container, so a run never sees files another run left behind.
    single_use_containers=True,
    # vLLM schedules every decode step on the host and each TP worker is its own
    # process, so reserve host CPU. The manifest records the CPU limit the run saw.
    cpu=32.0,
    memory=131072,
    volumes={CACHE: cache},
)


def _sha256(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


fetch_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub==0.26.2", "hf_transfer==0.1.8")
    .env({"HF_HOME": f"{CACHE}/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


@app.function(cpu=8.0, memory=16384, timeout=4 * 3600, volumes={CACHE: cache}, image=fetch_image)
def prefetch(models: list[dict]) -> list[str]:
    """Download pinned weights, config, and tokenizer into the volume and verify the shards."""
    from concurrent.futures import ProcessPoolExecutor

    from huggingface_hub import snapshot_download

    paths = []
    for model in models:
        # A consolidated original/ checkpoint, if the repo has one, is skipped.
        path = Path(snapshot_download(model["repo"], revision=model["revision"],
                                      allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
                                      ignore_patterns=["original/*"], max_workers=8))
        marker = path / ".verified-sha256.json"
        verified = json.loads(marker.read_text()) if marker.exists() else {}
        names = sorted(model["weights_sha256"])
        todo = [n for n in names if verified.get(n) != [(path / n).stat().st_size, model["weights_sha256"][n]]]
        with ProcessPoolExecutor(8) as pool:
            digests = dict(zip(todo, pool.map(_sha256, [str(path / n) for n in todo])))
        bad = [n for n in todo if digests[n] != model["weights_sha256"][n]]
        if bad:
            raise SystemExit(f"{model['repo']}: sha256 mismatch for {', '.join(bad)}")
        verified.update({n: [(path / n).stat().st_size, digests[n]] for n in todo})
        marker.write_text(json.dumps(verified, indent=1, sort_keys=True))
        paths.append(f"{path} ({len(names)} shards verified, {len(todo)} hashed now)")
    cache.commit()
    return paths


def _measure(device: str, workload: str, order: str, placement: str, plan_name: str,
             run_name: str) -> dict[str, bytes]:
    """Run one container's measurements and return the run's files."""
    out = Path(tempfile.mkdtemp(prefix="run-")) / "run"
    saved = Path(RESULTS) / run_name
    profiles = saved / "profiles"
    profiles.mkdir(parents=True, exist_ok=True)
    command = ["python", f"{REMOTE}/measure_tp_decode.py", "--plan", f"{REMOTE}/{plan_name}", "--device", device,
               "--workload", workload, "--out", str(out), "--profile-dir", str(profiles), "--order", order,
               "--placement", placement]
    offline = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    code = subprocess.run(command, env=offline).returncode
    files = {p.name: p.read_bytes() for p in sorted(out.iterdir()) if p.is_file()} if out.exists() else {}
    try:  # a failed copy must not lose the run, which is still returned below
        for name, data in files.items():
            (saved / name).write_bytes(data)
        (saved.parent / f"{run_name}.exit_code").write_text(f"{code}\n")
        cache.commit()
    except Exception as exc:
        print(f"could not save a copy in the volume: {exc!r}")
    files["exit_code.txt"] = f"{code}\n".encode()
    return files


@app.function(gpu="H100!:8", **GPU_OPTIONS)
def measure_h100(workload: str, order: str, placement: str, plan_name: str, run_name: str) -> dict[str, bytes]:
    return _measure("H100", workload, order, placement, plan_name, run_name)


@app.function(gpu="H200:8", **GPU_OPTIONS)
def measure_h200(workload: str, order: str, placement: str, plan_name: str, run_name: str) -> dict[str, bytes]:
    return _measure("H200", workload, order, placement, plan_name, run_name)


@app.function(gpu="A100-80GB:8", **GPU_OPTIONS)
def measure_a100(workload: str, order: str, placement: str, plan_name: str, run_name: str) -> dict[str, bytes]:
    return _measure("A100", workload, order, placement, plan_name, run_name)


FUNCTIONS = {"H100": measure_h100, "H200": measure_h200, "A100": measure_a100}


SCHEDULE = (("up", "low"), ("down", "high"), ("down", "low"), ("up", "high"))


def plan_jobs(plan: dict, devices: list[str], workloads: list[str], repeats: int, label: str,
              stamp: str) -> list[tuple[str, str, str, str, str]]:
    """(device, workload, order, placement, run folder name) for every container, in launch order.

    ``repeats`` of 0 uses the plan's repeats and its overrides.
    """
    jobs = []
    for device in devices:
        for workload in workloads:
            if not any(c["device"] == device and c["workload"] == workload for c in plan["configs"]):
                continue
            count = repeats or plan.get("repeats_overrides", {}).get(f"{device}:{workload}", plan["repeats"])
            for k in range(1, count + 1):
                order, placement = SCHEDULE[(k - 1) % len(SCHEDULE)]
                name = "-".join(p for p in (label, device.lower(), workload.replace("_", "-"), stamp, str(k)) if p)
                jobs.append((device, workload, order, placement, name))
    return jobs


@app.local_entrypoint()
def main(pilot: bool = False, devices: str = "", workloads: str = "", repeats: int = 0, label: str = ""):
    plan_name = "pilot-plan.json" if pilot else "plan.json"
    plan = json.loads((DATA / plan_name).read_text())
    runs_root = DATA / ("pilot-runs" if pilot else "runs")
    chosen_devices = [d for d in devices.split(",") if d] or list(plan["devices"])
    chosen_workloads = [w for w in workloads.split(",") if w] or list(plan["workloads"])
    unknown = sorted(set(chosen_devices) - set(plan["devices"]) | set(chosen_workloads) - set(plan["workloads"]))
    if unknown:
        raise SystemExit(f"not in the plan: {', '.join(unknown)}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jobs = plan_jobs(plan, chosen_devices, chosen_workloads, repeats, label or ("pilot" if pilot else ""), stamp)
    if not jobs:
        raise SystemExit("nothing to run")
    for *_, name in jobs:  # checked before any GPU time, so a name clash costs nothing
        if (runs_root / name).exists():
            raise SystemExit(f"{runs_root / name} already exists")
    used = sorted({job[1] for job in jobs})
    models = [{"repo": plan["workloads"][w]["hf_model"], "revision": plan["workloads"][w]["hf_revision"],
               "weights_sha256": plan["workloads"][w]["weights_sha256"]} for w in used]
    print("weights in the volume:", prefetch.remote(models))
    calls = [(FUNCTIONS[device].spawn(workload, order, placement, plan_name, name), name)
             for device, workload, order, placement, name in jobs]
    print(f"started {len(calls)} containers:", ", ".join(name for _, name in calls))
    failed = 0
    for call, name in calls:
        try:
            files = call.get()
        except Exception as exc:  # the container died and returned nothing
            print(f"{name}: no result ({exc!r}). A copy may be in the volume at tp-decode-results/{name}.")
            failed += 1
            continue
        target = runs_root / name
        target.mkdir(parents=True)
        code = int(files.pop("exit_code.txt").decode())
        for file_name, data in files.items():
            (target / file_name).write_bytes(data)
        print(f"{target.relative_to(DATA)}: wrote {len(files)} files (runner exit code {code})")
        failed += code != 0
    if failed:
        raise SystemExit(f"{failed} run(s) did not finish cleanly")
