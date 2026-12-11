"""Run measure_tp_decode.py on RunPod: one 8-GPU pod per (device, model, repeat).

The measurement does not depend on RunPod. The runner works on any node with
several NVIDIA GPUs. This launcher needs the standard library, ``ssh``, a RunPod API
key (``RUNPOD_API_KEY``, or the one ``runpodctl`` keeps in ``~/.runpod/config.toml``)
and an SSH key registered with the account.

    python paper/scripts/runpod_tp_decode.py plan                 # no pod: jobs, live stock, cost bound
    python paper/scripts/runpod_tp_decode.py run --spend          # every pod of plan.json, primary cell first
    python paper/scripts/runpod_tp_decode.py run --spend --pilot  # pilot-plan.json, into pilot-runs/
    python paper/scripts/runpod_tp_decode.py run --spend --devices H100 --workloads llama31_70b --only 1,2
    python paper/scripts/runpod_tp_decode.py run --spend --rehearse --devices A100 --workloads llama31_8b --only 1
    python paper/scripts/runpod_tp_decode.py sweep                # pods this launcher left behind
    python paper/scripts/runpod_tp_decode.py collect POD RUN      # a finished run, after a lost connection

Nothing is created without ``--spend``. Pods run one after another, and the launcher
stops at the first pod it cannot get or the first run that does not finish cleanly.
It also refuses to create a pod when the account's balance does not cover that pod's
whole time limit, because a pod that outlives the balance loses its run.

Each pod measures one model on one device type with all of its TP degrees and arms.
Repeats 1 to 4 of a (device, model) use (order, placement) = (up, low), (down, high),
(down, low), (up, high), the same schedule as ``modal_tp_decode.py``. ``--only`` picks
repeats by number, so a repeat keeps its order and placement when it runs alone.
Runs are written to ``paper/data/gpu-tp-decode/runs/<run>/`` (``pilot-runs/`` for the
pilot), with the pod's record next to the folder in ``<run>.pod.json``. The pod's log
and its raw profiler traces go to ``raw/<run>/``.

RunPod names a GPU type by the name NVML reports, so a pod asks for
``devices.<key>.expected_name`` from the plan, 8 of them, on Secure Cloud. ``plan``
checks those names against RunPod's catalog and shows where 8 are in stock. The
runner also refuses to measure unless all 8 GPUs report the plan's name.

A pod is new each time and has no shared volume, so a run never sees files another
run left behind. On the pod, a pinned ``uv`` builds a Python 3.11.18 environment from
``runpod-requirements.txt`` and the runner starts only if the installed packages
equal that file. The pod then downloads the pinned weights, checks every shard
against the plan's SHA-256, and measures offline (``HF_HUB_OFFLINE=1``).

Three things stop a pod. The launcher deletes it once the run's files are local, or
after ``--max-minutes``, also when it is interrupted or its terminal closes. A guard
process on the pod deletes the pod a few minutes after that limit, or half an hour
after the run finished when nobody came for its files. The guard starts with the
run, so during boot and upload only the launcher watches the pod. A RunPod balance
is prepaid, so it caps whatever is left. ``sweep`` lists every pod this launcher made
that still exists.

One pod is left running on purpose: a run that finished cleanly and whose files
could not be copied. The launcher stops and names the pod, ``collect`` copies the
files once the connection is back, and the guard deletes the pod half an hour after
the run finished. For a launch of many hours, start the launcher under ``tmux`` or
``nohup`` so that a closed terminal does not end it.

``--rehearse`` runs the path on one GPU for about a dollar: the environment, the
download, a short vLLM generation, the board's energy counter, and the pod deleting
itself. The runner needs all 8 GPUs and stops at once there. On a Mac the launcher
starts ``caffeinate`` so the machine does not idle-sleep during a run. A closed lid
still stops the launcher, and then only the guard is left.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, sleep

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "gpu-tp-decode"
REMOTE = "/root/tp-decode"
WORK = "/root/tp-decode-work"
HARNESS = ("measure_tp_decode.py", "tp_collectives.py", "tp_profile.py", "gpu_energy_protocol.py")
PLANS = ("plan.json", "pilot-plan.json")
REQUIREMENTS = "runpod-requirements.txt"
FETCH_PINS = ("huggingface_hub==0.26.2", "hf_transfer==0.1.8")
# The installer and interpreter versions the Modal containers recorded.
UV_PIN = "uv==0.13.6"
PYTHON = "3.11.18"
# An official RunPod image: it starts sshd from the account's keys and ships a uv, which
# is used once to install the pinned uv. The image's Python and PyTorch are not used.
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
API = "https://api.runpod.io/v2"
PREFIX = "tp-decode-"
SCHEDULE = (("up", "low"), ("down", "high"), ("down", "low"), ("up", "high"))
# Pod-side exit codes for a step that failed before or around the runner, whose own codes are 0, 1 and 2.
FAILED = {"environment": 64, "weights": 65, "measurement": 70}
GUARD_MARGIN_MINUTES = 5
# A finished run nobody came for: the pod deletes itself this long after the fetch window.
IDLE_MARGIN_MINUTES = 20
STARTED = "tp-decode-run-started"
# How often the launcher asks a pod for its state. Each ask is one short SSH session on the pod.
POLL_SECONDS = 60
SIGNALS = tuple(getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, name))
SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", f"UserKnownHostsFile={os.devnull}",
               "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30")


class PodError(RuntimeError):
    """A pod could not be created, reached, or used."""

    refused = False  # True when RunPod gave a clear no to a create request


def say(*parts) -> None:
    """Print a progress line. A closed terminal must not stop the cleanup that follows."""
    try:
        print(*parts, flush=True)
    except (OSError, ValueError):
        pass


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- RunPod API


class Api:
    """RunPod's REST API (https://api.runpod.io/v2/openapi.json). Returns (HTTP status, decoded body)."""

    def __init__(self, key: str, base: str = ""):
        self._key, self.base = key, base or API

    def call(self, method: str, path: str, body: dict | None = None) -> tuple[int, object]:
        request = urllib.request.Request(
            self.base + path, method=method, data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                     "Accept": "application/json", "User-Agent": "mlsysim-tp-decode"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as exc:
            status, raw = exc.code, exc.read()
        try:
            return status, json.loads(raw) if raw else None
        except ValueError:
            return status, raw.decode("utf-8", "replace")[:500]


def api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "")
    config = Path.home() / ".runpod" / "config.toml"
    if not key and config.exists():
        for line in config.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "apikey":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit("no RunPod API key: set RUNPOD_API_KEY or run `runpodctl doctor`")
    return key


def ask(api, method: str, path: str, body: dict | None = None) -> tuple[int, object]:
    """One API call that never raises: status 0 and the error's text when RunPod could not be reached."""
    try:
        return api.call(method, path, body)
    except Exception as exc:  # no network, a cut connection, a proxy's page
        return 0, repr(exc)


def stock(api, gpu_id: str, count: int) -> dict:
    """Secure Cloud price and stock for ``count`` GPUs of one type in one pod."""
    query = f"?include=AVAILABILITY&product=POD&cloud=SECURE&count={count}"
    status, gpu = ask(api, "GET", f"/catalog/gpus/{urllib.parse.quote(gpu_id)}{query}")
    if status != 200 or not isinstance(gpu, dict) or "secure" not in (gpu.get("price") or {}):
        return {"known": False, "detail": f"RunPod's catalog answered {status} for {gpu_id!r}"}
    centers = {c["id"]: c["availability"] for c in gpu.get("dataCenters", []) if c.get("availability") != "NONE"}
    return {"known": True, "per_gpu_hour": gpu["price"]["secure"],
            "max_count": (gpu.get("maxCount") or {}).get("secure", count),
            "available": gpu.get("availability") != "NONE", "data_centers": centers}


def pod_body(plan: dict, device: str, name: str, disk_gb: int, data_centers: list[str], rehearse: bool) -> dict:
    """The pod request: the plan's GPU name and count, an sshd, and a local disk for the weights."""
    spec = plan["devices"][device]
    body = {"name": PREFIX + name, "image": IMAGE, "cloud": "SECURE",
            "gpu": {"id": spec["expected_name"], "count": 1 if rehearse else spec["gpus"]},
            "disk": disk_gb, "ports": ["22/tcp"], "startSsh": True}
    if data_centers:
        body["dataCenterIds"] = list(data_centers)
    return body


def pod_state(api, pod_id: str) -> str | None:
    """A pod's status, "GONE" once it is deleted, or None when RunPod could not be asked."""
    status, pod = ask(api, "GET", f"/pods/{pod_id}")
    if status == 404:
        return "GONE"
    if status != 200 or not isinstance(pod, dict):
        return None
    return "GONE" if pod.get("status") == "TERMINATED" else pod.get("status")


def delete_pod(api, pod_id: str, tries: int = 20) -> bool:
    """Delete a pod and confirm it is gone, trying for about five minutes. False means it may still be running."""
    for attempt in range(tries):
        status, _body = ask(api, "DELETE", f"/pods/{pod_id}")
        state = "GONE" if status == 404 else pod_state(api, pod_id)
        if state == "GONE" or (status == 204 and state is None):
            return True
        if attempt + 1 < tries:
            say(f"deleting pod {pod_id}: RunPod answered {status} and the pod is {state}. Trying again.")
            sleep(15)
    return False


def pods_named(api, name: str) -> list[str] | None:
    """Ids of the pods with this name, or None when RunPod could not be asked.

    For a create request whose answer never arrived, because the pod may exist all the same.
    """
    found = None
    for _ in range(6):  # for a minute, because RunPod may list a new pod a little after it made it
        status, listing = ask(api, "GET", "/pods")
        if status == 200 and isinstance(listing, dict):
            found = [pod["id"] for pod in listing.get("pods", []) if pod.get("name") == name and pod.get("id")]
            if found:
                break
        sleep(10)
    return found


def create_pod(api, body: dict) -> dict:
    """Create a pod and return it. Raises PodError otherwise.

    ``refused`` on the error is True for a clear no. Without it the pod may exist, and
    the caller looks for it by name.
    """
    status, pod = ask(api, "POST", "/pods", body)
    if status in (200, 201) and isinstance(pod, dict) and pod.get("id"):
        return pod
    error = PodError(f"RunPod did not create the pod ({status}): {json.dumps(pod)[:400]}" if status
                     else f"no answer from RunPod when creating the pod ({pod})")
    error.refused = 400 <= status < 500
    raise error


# --------------------------------------------------------------------------- SSH


def ssh(target: dict, command: str, timeout: float = 120, data: bytes | None = None,
        stdout=subprocess.PIPE) -> subprocess.CompletedProcess:
    """One non-interactive command on the pod. Exit code 255 means the connection failed."""
    identity = ["-i", target["key"]] if target.get("key") else []
    argv = ["ssh", *SSH_OPTIONS, *identity, "-p", str(target["port"]), f"{target['user']}@{target['host']}", command]
    stdin = {"stdin": subprocess.DEVNULL} if data is None else {"input": data}
    try:
        return subprocess.run(argv, stdout=stdout, stderr=subprocess.PIPE, timeout=timeout, **stdin)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(argv, 255, b"", b"timed out")


def _target(pod: dict, key: str) -> dict | None:
    direct = (pod.get("ssh") or {}).get("direct")
    if not direct:
        return None
    return {"host": direct["host"], "port": direct["port"], "user": direct.get("username") or "root", "key": key}


def wait_for_ssh(api: Api, pod_id: str, key: str, minutes: float) -> tuple[dict, dict]:
    """Poll until the pod answers a command over its published SSH port. Returns (target, pod)."""
    deadline, refused = monotonic() + minutes * 60, 0
    while monotonic() < deadline:
        status, pod = ask(api, "GET", f"/pods/{pod_id}")
        pod = pod if status == 200 and isinstance(pod, dict) else {}
        if status == 404 or pod.get("status") in ("EXITED", "ERROR", "TERMINATED"):
            raise PodError(f"pod {pod_id} stopped before SSH was up")
        target = _target(pod, key)
        if target:
            result = ssh(target, "true", timeout=40)
            if result.returncode == 0:
                return target, pod
            refused = refused + 1 if b"Permission denied" in result.stderr else 0
            if refused >= 6:  # a minute of refusals: sshd is up and does not accept this key
                raise PodError("the pod refused the SSH key. Register the key with RunPod or pass --ssh-key.")
        sleep(10)
    raise PodError(f"pod {pod_id} did not answer SSH within {minutes:g} minutes")


def upload(target: dict, files: dict[str, bytes], remote_dir: str) -> None:
    buffer, stamp = io.BytesIO(), int(datetime.now(timezone.utc).timestamp())
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size, member.mode, member.mtime, member.uname, member.gname = len(data), 0o644, stamp, "root", "root"
            tar.addfile(member, io.BytesIO(data))
    remote = shlex.quote(remote_dir)
    result = ssh(target, f"mkdir -p {remote} && tar -C {remote} -xf -", data=buffer.getvalue())
    if result.returncode:
        raise PodError(f"upload failed: {result.stderr.decode('utf-8', 'replace')[-300:]}")


def pod_files() -> dict[str, bytes]:
    """The files every pod of one launch gets. They are read once, so a later edit does not reach a later pod."""
    paths = {name: HERE / name for name in HARNESS}
    paths.update({name: DATA / name for name in (*PLANS, REQUIREMENTS)})
    paths[Path(__file__).name] = Path(__file__).resolve()
    return {name: path.read_bytes() for name, path in paths.items()}


def start_command(job: tuple, plan_name: str, guard_minutes: float, idle_minutes: float, smoke: bool) -> str:
    """The shell line that starts the pod-side run and prints STARTED once the run is alive.

    The run is one background command with its own log file, so the SSH session ends
    at once. A list such as ``a && b &`` would keep the session's output open for as
    long as the run lives.
    """
    device, workload, order, placement, name = job
    argv = ["python3", f"{REMOTE}/{Path(__file__).name}", "pod-run", "--device", device, "--workload", workload,
            "--order", order, "--placement", placement, "--plan-name", plan_name, "--run-name", name,
            "--guard-minutes", f"{guard_minutes:g}", "--idle-minutes", f"{idle_minutes:g}", *(["--smoke"] * smoke)]
    work, log, pid = (shlex.quote(path) for path in (WORK, f"{WORK}/{name}.log", f"{WORK}/{name}.pid"))
    return (f"mkdir -p {work} || exit 1; rm -f {pid}; "
            f"nohup {shlex.join(argv)} > {log} 2>&1 < /dev/null & "
            f"for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do test -s {pid} && break; sleep 1; done; "
            f"{_alive(pid)} && echo {STARTED}")


def _alive(pid_file: str) -> str:
    """A shell test that the process named in a pid file runs. ``kill -0`` alone also passes for a zombie."""
    return (f'p="$(cat {pid_file} 2>/dev/null)"; kill -0 "$p" 2>/dev/null '
            f"&& ! grep -qs '^State:[[:space:]]*Z' \"/proc/$p/status\"")


def start(target: dict, job: tuple, plan_name: str, guard_minutes: float, idle_minutes: float,
          smoke: bool = False) -> None:
    """Start the pod-side run detached from the SSH session, logging on the pod."""
    result = ssh(target, start_command(job, plan_name, guard_minutes, idle_minutes, smoke), timeout=90)
    if result.returncode or STARTED.encode() not in result.stdout:
        raise PodError("could not start the run on the pod: "
                       + (result.stderr.decode("utf-8", "replace")[-300:] or "it ended at once"))


def poll_command(name: str) -> str:
    """The shell line that says whether the pod-side run has finished, is alive, or ended without an exit code."""
    marker, log, pid = (shlex.quote(path) for path in (f"{WORK}/results/{name}.exit_code", f"{WORK}/{name}.log",
                                                       f"{WORK}/{name}.pid"))
    code = f'echo "tp-decode-exit=$(cat {marker})"'
    return (f"if test -s {marker}; then {code}; "
            f"elif {_alive(pid)}; then echo tp-decode-alive; tail -n 1 {log} 2>/dev/null; "
            f"else sleep 3; if test -s {marker}; then {code}; else echo tp-decode-dead; fi; fi")


def wait_done(api, pod_id: str, target: dict, name: str, minutes: float) -> tuple[int | None, str]:
    """(exit code, "") once the pod-side run has written its code, or (None, why) when it will not or did not in time."""
    poll = poll_command(name)
    deadline, misses, shown = monotonic() + minutes * 60, 0, None
    while True:
        result = ssh(target, poll, timeout=60)
        text = result.stdout.decode("utf-8", "replace")
        tag = re.search(r"^tp-decode-(exit=(-?\d+)|alive|dead)[ \t]*$", text, re.M) if result.returncode == 0 else None
        if tag and tag.group(2):
            return int(tag.group(2)), ""
        if tag and tag.group(1) == "dead":
            return None, "the run on the pod ended without an exit code"
        if tag:
            misses, line = 0, text[tag.end():].strip()
            if line and line != shown:
                say(f"  {name}: {line[-160:]}")
                shown = line
        else:
            misses += 1
            if misses % 10 == 0 and pod_state(api, pod_id) in ("GONE", "EXITED", "ERROR"):
                return None, "the pod is gone"
        if monotonic() >= deadline:
            return None, f"the run was not finished after {minutes:g} minutes"
        sleep(POLL_SECONDS)


def _run_files(raw: bytes) -> dict[str, bytes]:
    """The top-level regular files of the run folder's tar, checked against the manifest's hash of the trials."""
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for member in tar.getmembers():
            path = Path(member.name)
            if member.isfile() and len(path.parts) == 1:  # the run's own files, never a path outside the folder
                files[path.name] = tar.extractfile(member).read()
    if "manifest.json" in files:
        wanted = json.loads(files["manifest.json"]).get("trials_sha256")
        if wanted and hashlib.sha256(files.get("trials.jsonl", b"")).hexdigest() != wanted:
            raise ValueError("trials.jsonl does not match the SHA-256 in the manifest")
    return files


def fetch(target: dict, name: str, run_dir: Path, raw_dir: Path, minutes: float, required: bool = True) -> dict:
    """Copy the run's files, then the log, the pod-side record and the raw traces. Returns what was fetched.

    A required copy is tried until ``minutes`` have passed and then raises PodError. A pod
    that never reached the runner has no run files, and then no run folder is made.
    """
    deadline, source = monotonic() + minutes * 60, shlex.quote(f"{WORK}/results/{name}")
    fetched = {"run_files": [], "problems": []}

    def left() -> float:
        return max(30.0, deadline - monotonic())

    while True:
        result = ssh(target, f"tar -C {source} -cf - .", timeout=left())
        try:
            problem = result.stderr.decode("utf-8", "replace")[-300:] or f"ssh exit code {result.returncode}"
            files = _run_files(result.stdout) if result.returncode == 0 else None
        except (tarfile.TarError, ValueError) as exc:
            problem, files = repr(exc), None
        if files is not None:
            break
        if not required or monotonic() + 20 >= deadline:
            if required:
                raise PodError(f"could not copy the run's files from the pod: {problem}")
            fetched["problems"].append(f"run files: {problem}")
            files = {}
            break
        say(f"  {name}: copying the run's files failed ({problem.strip()[-120:]}). Trying again.")
        sleep(20)
    try:
        for file_name, data in files.items():
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / file_name).write_bytes(data)
        raw_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PodError(f"could not write the run's files here: {exc!r}") from exc
    fetched["run_files"] = sorted(files)
    deadline = monotonic() + minutes * 60  # the log, the records and the traces get as long again
    for remote, local in ((f"{WORK}/{name}.log", "launcher.log"), (f"{WORK}/guard.log", "guard.log"),
                          (f"{WORK}/results/{name}.pod-side.json", "pod-side.json")):
        result = ssh(target, f"cat {shlex.quote(remote)}", timeout=min(120.0, left()))
        if result.returncode == 0:
            (raw_dir / local).write_bytes(result.stdout)
        elif required or local == "launcher.log":
            fetched["problems"].append(f"{local} was not copied")
    traces = raw_dir / "profiles.tar"
    for attempt in range(2):
        with open(traces, "wb") as handle:
            result = ssh(target, f"tar -C {shlex.quote(WORK + '/profiles')} -cf - {shlex.quote(name)}",
                         timeout=left(), stdout=handle)
        if result.returncode == 0 or attempt or monotonic() + 30 >= deadline:
            break
    if result.returncode:
        traces.unlink()
        fetched["traces"] = "not fetched: " + (result.stderr.decode("utf-8", "replace")[-200:] or "no traces")
        if required:
            fetched["problems"].append("the raw profiler traces were not copied")
    else:
        fetched["traces"] = f"{traces.name}, {traces.stat().st_size} bytes"
    return fetched


# --------------------------------------------------------------------------- jobs


def plan_jobs(plan: dict, devices: list[str], workloads: list[str], repeats: int, label: str, stamp: str,
              only: tuple[int, ...] = ()) -> list[tuple[str, str, str, str, str]]:
    """(device, workload, order, placement, run folder name) for every pod.

    ``repeats`` of 0 uses the plan's repeats and its overrides. ``only`` keeps the
    repeats with those numbers.
    """
    jobs = []
    for device in devices:
        for workload in workloads:
            if not any(c["device"] == device and c["workload"] == workload for c in plan["configs"]):
                continue
            count = repeats or plan.get("repeats_overrides", {}).get(f"{device}:{workload}", plan["repeats"])
            for k in range(1, count + 1):
                if only and k not in only:
                    continue
                order, placement = SCHEDULE[(k - 1) % len(SCHEDULE)]
                name = "-".join(p for p in (label, device.lower(), workload.replace("_", "-"), stamp, str(k)) if p)
                jobs.append((device, workload, order, placement, name))
    return jobs


def launch_order(plan: dict, jobs: list[tuple]) -> list[tuple]:
    """The plan's primary cell first, then the rest in plan order."""
    primary = plan.get("primary_cell") or {}
    return sorted(jobs, key=lambda job: (job[0], job[1]) != (primary.get("device"), primary.get("workload")))


def select(args) -> tuple[str, dict, Path, list[tuple]]:
    """(plan file name, plan, local runs folder, jobs in launch order) for the command line's choice."""
    plan_name = "pilot-plan.json" if args.pilot else "plan.json"
    plan = json.loads((DATA / plan_name).read_text())
    runs_root = DATA / ("rehearsal-runs" if args.rehearse else "pilot-runs" if args.pilot else "runs")
    devices = [d for d in args.devices.split(",") if d] or list(plan["devices"])
    workloads = [w for w in args.workloads.split(",") if w] or list(plan["workloads"])
    unknown = sorted(set(devices) - set(plan["devices"]) | set(workloads) - set(plan["workloads"]))
    if unknown:
        raise SystemExit(f"not in the plan: {', '.join(unknown)}")
    if not re.fullmatch(r"[A-Za-z0-9-]*", args.label):
        raise SystemExit("--label takes letters, digits and hyphens")
    if not re.fullmatch(r"[0-9,]*", args.only):
        raise SystemExit("--only takes repeat numbers, for example 1,2")
    only = tuple(int(k) for k in args.only.split(",") if k)
    label = args.label or ("rehearsal" if args.rehearse else "pilot" if args.pilot else "")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jobs = launch_order(plan, plan_jobs(plan, devices, workloads, args.repeats, label, stamp, only))
    if not jobs:
        raise SystemExit("nothing to run")
    for *_, name in jobs:  # checked before any pod exists, so a name clash costs nothing
        if (runs_root / name).exists():
            raise SystemExit(f"{runs_root / name} already exists")
    return plan_name, plan, runs_root, jobs


def cost_bound(jobs: list[tuple], rates: dict[str, float], minutes: float) -> float:
    """What the jobs cost if every pod ran for its whole time limit."""
    return sum(rates[job[0]] * minutes / 60 for job in jobs)


# --------------------------------------------------------------------------- local commands


def cmd_plan(args, api: Api | None = None) -> int:
    plan_name, plan, runs_root, jobs = select(args)
    print(f"{plan_name}: {len(jobs)} pod(s), one after another, into {runs_root.relative_to(DATA)}/")
    for device, workload, order, placement, name in jobs:
        print(f"  {name}: {device} {workload} order={order} placement={placement}")
    try:
        api = api or Api(api_key())
    except SystemExit as exc:
        print(f"stock and prices were not checked ({exc})")
        return 0
    limit = args.boot_minutes + args.max_minutes + args.fetch_minutes
    rates, missing = {}, False
    for device in dict.fromkeys(job[0] for job in jobs):
        spec = plan["devices"][device]
        count = 1 if args.rehearse else spec["gpus"]
        found = stock(api, spec["expected_name"], count)
        if not found["known"]:
            print(f"{device}: {found['detail']}")
            missing = True
            continue
        rates[device] = found["per_gpu_hour"] * count
        centers = ", ".join(f"{c} ({a.lower()})" for c, a in sorted(found["data_centers"].items())) or "none right now"
        print(f"{device}: {count} x {spec['expected_name']} is ${rates[device]:.2f} per pod-hour on Secure Cloud. "
              f"In stock: {centers}.")
        if count > found["max_count"]:
            print(f"  RunPod gives at most {found['max_count']} of these to one pod.")
    if not missing:
        print(f"Cost bound: ${cost_bound(jobs, rates, limit):.2f} if every pod ran its whole {limit:g}-minute limit "
              "(boot, run and fetch).")
    status, balance = ask(api, "GET", "/billing/balance")
    if status == 200 and isinstance(balance, dict) and "balanceAmount" in balance:
        print(f"Account balance: ${balance['balanceAmount']:.2f} ({str(balance.get('billingMode', '')).lower()}).")
    return 0


def funds_problem(api, found: dict, count: int, minutes: float) -> str:
    """Why a pod must not be created for lack of funds, or "" when the balance covers its whole time limit."""
    if not found.get("known"):
        return "RunPod's price for this pod could not be read, so its cost bound is unknown"
    need = found["per_gpu_hour"] * count * minutes / 60
    status, balance = ask(api, "GET", "/billing/balance")
    if status != 200 or not isinstance(balance, dict) or "balanceAmount" not in balance:
        return f"the account balance could not be read (RunPod answered {status})"
    if str(balance.get("billingMode", "PREPAID")).upper() == "PREPAID" and balance["balanceAmount"] < need:
        return (f"the balance of ${balance['balanceAmount']:.2f} does not cover this pod's {minutes:g}-minute limit "
                f"(${need:.2f}). Add funds or lower --max-minutes.")
    return ""


def _stop(signum, _frame):
    """End the launcher on the first signal and ignore later ones, so that the pod is still deleted."""
    for number in SIGNALS:
        signal.signal(number, signal.SIG_IGN)
    if signum == getattr(signal, "SIGINT", None):
        raise KeyboardInterrupt
    raise SystemExit(128 + signum)


@contextlib.contextmanager
def held_signals():
    """Hold signals back while a pod is being deleted, then act on the first one that came."""
    seen = []
    old = {number: signal.signal(number, lambda signum, _frame: seen.append(signum)) for number in SIGNALS
           if signal.getsignal(number) is not signal.SIG_IGN}  # a signal nohup turned off is left off
    try:
        yield
    finally:
        for number, handler in old.items():
            signal.signal(number, signal.SIG_DFL if handler is None else handler)
    if seen:
        _stop(seen[0], None)


def keep_awake() -> None:
    """On a Mac, keep the machine from idle sleep for as long as this launcher runs."""
    if sys.platform == "darwin":
        try:
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass


def run_job(api, args, plan_name: str, plan: dict, job: tuple, runs_root: Path, files: dict[str, bytes],
            state: dict) -> dict:
    """Run one pod from creation to deletion and return its record, which is also written next to the run.

    Raises PodError only if no create request was sent. ``state`` is what ``clean_up``
    needs, kept by the caller so that it can finish a cleanup a signal cut short.
    """
    device, _workload, _order, _placement, name = job
    spec = plan["devices"][device]
    count = 1 if args.rehearse else spec["gpus"]
    waited = 0
    while True:
        found = stock(api, spec["expected_name"], count)
        if found.get("available", True):
            break
        if waited >= args.wait_minutes:
            raise PodError(f"RunPod has no pod with {count} x {spec['expected_name']} in stock")
        say(f"{name}: waiting for stock ({waited} of {args.wait_minutes} minutes)")
        sleep(120)
        waited += 2
    short = funds_problem(api, found, count, args.boot_minutes + args.max_minutes + args.fetch_minutes)
    if short:
        raise PodError(short)
    centers = [c for c in args.data_centers.split(",") if c]
    body = pod_body(plan, device, name, args.disk_gb, centers, args.rehearse)
    raw_dir = DATA / "raw" / name
    record = {"run": name, "platform": "RunPod Secure Cloud", "pod_id": None, "request": body,
              "files_sha256": {file_name: hashlib.sha256(data).hexdigest() for file_name, data in files.items()},
              "create_sent_utc": _utc(), "exit_code": None}
    # "answer" is "none" until RunPod answers the create request, because the pod may exist all the same.
    state.update({"record": record, "path": runs_root / f"{name}.pod.json", "pod_id": None, "answer": "none",
                  "keep": False, "cleaned": False})
    try:
        try:
            pod_id = create_pod(api, body)["id"]
        except PodError as exc:
            state["answer"] = "refused" if exc.refused else "none"
            raise
        state.update({"pod_id": pod_id, "answer": "created"})
        record.update({"pod_id": pod_id, "created_utc": _utc()})
        say(f"{name}: pod {pod_id} created")
        target, pod = wait_for_ssh(api, pod_id, args.ssh_key, args.boot_minutes)
        record.update({"ssh_ready_utc": _utc(), "data_center": pod.get("dataCenterId"), "gpu": pod.get("gpu"),
                       "cost_per_hour": pod.get("cost"), "host_cuda_version": pod.get("cudaVersion")})
        say(f"{name}: SSH is up in {record['data_center']} at ${record['cost_per_hour']} per hour")
        upload(target, files, REMOTE)
        try:
            start(target, job, plan_name, args.max_minutes + args.fetch_minutes + GUARD_MARGIN_MINUTES,
                  args.fetch_minutes + IDLE_MARGIN_MINUTES, smoke=args.rehearse)
        except PodError:  # keep the pod's log, which has the reason
            record["fetched"] = fetch(target, name, raw_dir / "partial", raw_dir, 2, required=False)
            raise
        record["started_utc"] = _utc()
        code, why = wait_done(api, pod_id, target, name, args.max_minutes)
        record.update({"finished_utc": _utc(), "exit_code": code})
        if code is None:  # keep the log and whatever the run wrote, for the reason
            record["error"] = why
            say(f"{name}: {why}")
            record["fetched"] = fetch(target, name, raw_dir / "partial", raw_dir, min(args.fetch_minutes, 3),
                                      required=False)
        else:
            state["keep"] = code == 0 and not args.rehearse  # a clean run's only copy is on the pod until fetched
            record["fetched"] = fetch(target, name, runs_root / name, raw_dir, args.fetch_minutes)
            state["keep"] = False
        side = raw_dir / "pod-side.json"
        record["pod_side"] = json.loads(side.read_text()) if side.exists() else None
        if code is not None and args.rehearse:
            record["self_delete"] = rehearse_self_delete(api, pod_id, target)
    except PodError as exc:
        record["error"] = str(exc)
        say(f"{name}: {exc}")
    except BaseException:  # Ctrl-C, SIGTERM, a closed terminal: the pod goes, whatever it was doing
        state["keep"] = False
        raise
    finally:
        clean_up(api, state)
    return record


def clean_up(api, state: dict) -> None:
    """Delete the job's pod, or find it by name when RunPod never answered, and write the pod's record.

    Runs once per job. Signals are held back while it runs.
    """
    if not state or state["cleaned"]:
        return
    with held_signals():
        record, name = state["record"], state["record"]["request"]["name"]
        pod_id = state["pod_id"]
        if pod_id is not None and state["keep"]:
            record.update({"deleted": False, "left_for_collect": True})
            say(f"POD {pod_id} WAS LEFT RUNNING. Its run finished and the files could not be copied, so deleting "
                f"it would lose them. Run `python {Path(__file__).name} collect {pod_id} {record['run']}` once the "
                "connection is back. The pod deletes itself half an hour after its run finished.")
        elif pod_id is not None:
            record["deleted"] = delete_pod(api, pod_id)
        elif state["answer"] == "none":
            orphans = pods_named(api, name)
            record["found_by_name"] = orphans
            record["deleted"] = bool(orphans) and all([delete_pod(api, orphan) for orphan in orphans])
            if orphans == []:
                say(f"RunPod gave no clear answer to the create request, and no pod named {name} is listed. One "
                    f"may still appear. Run `python {Path(__file__).name} sweep` in a few minutes.")
        else:
            record["deleted"] = True
        record["cleaned_utc"] = _utc()
        try:
            state["path"].parent.mkdir(parents=True, exist_ok=True)
            state["path"].write_text(json.dumps(record, indent=1) + "\n")
        except (OSError, ValueError) as exc:
            say(f"{record['run']}: the pod's record was not written ({exc!r})")
        if not record["deleted"] and not record.get("left_for_collect") and record.get("found_by_name") != []:
            say(f"A POD NAMED {name} MAY STILL BE RUNNING ({pod_id or 'id unknown'}). Delete it in the RunPod "
                f"console, or run `python {Path(__file__).name} sweep --delete`.")
        state["cleaned"] = True


def rehearse_self_delete(api, pod_id: str, target: dict) -> dict:
    """Ask the pod to delete itself the way its guard would, and watch whether it goes."""
    result = ssh(target, f"python3 {REMOTE}/{Path(__file__).name} pod-guard --minutes 0 --once", timeout=200)
    said = (result.stdout + result.stderr).decode("utf-8", "replace").strip()[-400:]
    for _ in range(18):
        if pod_state(api, pod_id) == "GONE":
            return {"worked": True, "said": said}
        sleep(10)
    return {"worked": False, "said": said}


def rehearsal_passed(record: dict) -> bool:
    """Print what a rehearsal pod showed. True when every step and check worked."""
    side = record.get("pod_side") or {}
    steps = side.get("seconds", {})
    checks = {"the environment was built and equals the requirements": "environment" in steps,
              "the weights were downloaded and verified": "weights" in steps}
    details = {}
    for text, result in (side.get("smoke") or {"the one-GPU checks ran": {"ok": False}}).items():
        checks[text], details[text] = bool(result.get("ok")), str(result.get("detail", ""))
    checks.update({"the runner was started": "measurement" in steps,
                   "the pod deleted itself when asked": bool((record.get("self_delete") or {}).get("worked")),
                   "the pod is confirmed deleted": bool(record.get("deleted"))})
    for text, passed in checks.items():
        say(f"  {'ok' if passed else 'NO'}: {text}" + (f" ({details[text]})" if details.get(text) else ""))
    host = side.get("host") or {}
    if host:
        sizes = {key: "unknown" if host.get(key) is None else f"{host[key] / 2**30:.0f} GiB"
                 for key in ("memory_bytes", "dev_shm_bytes", "disk_free_bytes")}
        say(f"  the pod sees {host.get('cpu_count')} CPUs, {sizes['memory_bytes']} of memory, "
            f"{sizes['dev_shm_bytes']} of /dev/shm and {sizes['disk_free_bytes']} of free disk (cgroup limits: "
            f"cpu {host.get('cgroup_cpu_max')}, memory {host.get('cgroup_memory_max')})")
    return all(checks.values())


def run_finished(record: dict) -> bool:
    """True when the runner exited with 0, its two files are here, and the pod is confirmed deleted."""
    files = set((record.get("fetched") or {}).get("run_files", []))
    return (record.get("exit_code") == 0 and bool(record.get("deleted")) and "error" not in record
            and {"manifest.json", "trials.jsonl"} <= files)


def cmd_run(args, api: Api | None = None) -> int:
    plan_name, plan, runs_root, jobs = select(args)
    if not args.spend:
        print(f"{len(jobs)} pod(s) would be created. Nothing was created. Add --spend to create them, and see "
              "`plan` for the cost bound.")
        return 0
    api = api or Api(api_key())
    status, keys = ask(api, "GET", "/account/ssh-keys")
    if status == 200 and isinstance(keys, dict) and not keys.get("keys"):
        raise SystemExit("No SSH key is registered with the RunPod account, so no pod could be reached. Add a "
                         "public key in the RunPod console under Settings.")
    if status != 200:
        say(f"The account's SSH keys could not be read (RunPod answered {status}), so they were not checked.")
    files = pod_files()
    keep_awake()
    for number in SIGNALS:  # a pod is still deleted after any of these
        if signal.getsignal(number) is not signal.SIG_IGN:  # a signal nohup turned off is left off
            signal.signal(number, _stop)
    for index, job in enumerate(jobs):
        name, state = job[-1], {}
        try:
            record = run_job(api, args, plan_name, plan, job, runs_root, files, state)
        except PodError as exc:
            say(f"{name}: {exc}")
            record = {"exit_code": None, "deleted": True}
        except BaseException:  # a signal that cut run_job's own cleanup short
            clean_up(api, state)
            raise
        if args.rehearse:
            say(f"{name}: rehearsal, runner exit code {record['exit_code']}")
            if rehearsal_passed(record):
                continue
        elif run_finished(record):
            missed = (record.get("fetched") or {}).get("problems", [])
            say(f"{(runs_root / name).relative_to(DATA)}: finished (runner exit code 0)")
            if not missed:
                continue
            say(f"The run's own files are complete, but {', '.join(missed)}.")
        else:
            say(f"{name}: not finished cleanly (runner exit code {record['exit_code']})")
        say(f"Stopping with {len(jobs) - index - 1} pod(s) not started.")
        return 1
    return 0


def cmd_sweep(args, api: Api | None = None) -> int:
    api = api or Api(api_key())
    status, listing = ask(api, "GET", "/pods")
    if status != 200 or not isinstance(listing, dict):
        raise SystemExit(f"RunPod answered {status}")
    mine = [pod for pod in listing.get("pods", []) if str(pod.get("name", "")).startswith(PREFIX)]
    if not mine:
        print(f"no pod named {PREFIX}* exists")
        return 0
    left = 0
    for pod in mine:
        print(f"{pod['id']} {pod['name']} {pod.get('status')} ${pod.get('cost')}/h created {pod.get('createdAt')}")
        if args.delete:
            gone = delete_pod(api, pod["id"])
            print("  deleted" if gone else "  NOT deleted")
            left += not gone
    if not args.delete:
        print("add --delete to delete them")
    return 1 if left or not args.delete else 0


def cmd_collect(args, api: Api | None = None) -> int:
    api = api or Api(api_key())
    status, pod = ask(api, "GET", f"/pods/{args.pod}")
    target = _target(pod, args.ssh_key) if status == 200 and isinstance(pod, dict) else None
    if not target:
        raise SystemExit(f"pod {args.pod} has no SSH address (RunPod answered {status})")
    runs_root = DATA / ("rehearsal-runs" if args.rehearse else "pilot-runs" if args.pilot else "runs")
    code, why = wait_done(api, args.pod, target, args.run, 0)
    if code is None:
        print(f"{why}. The pod was left as it is.")
        return 1
    record = {"run": args.run, "platform": "RunPod Secure Cloud", "pod_id": args.pod, "collected_utc": _utc(),
              "exit_code": code, "data_center": pod.get("dataCenterId"), "cost_per_hour": pod.get("cost")}
    try:
        record["fetched"] = fetch(target, args.run, runs_root / args.run, DATA / "raw" / args.run,
                                  args.fetch_minutes)
    except PodError as exc:
        print(f"{exc}. The pod was left as it is.")
        return 1
    print(f"{args.run}: runner exit code {code}, fetched {record['fetched']}")
    if not args.keep:
        record["deleted"] = delete_pod(api, args.pod)
        print("pod deleted" if record["deleted"] else f"POD {args.pod} MAY STILL BE RUNNING")
    runs_root.mkdir(parents=True, exist_ok=True)
    (runs_root / f"{args.run}.collect.json").write_text(json.dumps(record, indent=1) + "\n")
    return 0 if record.get("deleted", True) else 1


# --------------------------------------------------------------------------- on the pod


def read_requirements(path: Path) -> dict[str, str]:
    """{normalized name: version} for the ``name==version`` lines of a requirements file."""
    pins = {}
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, _, version = line.partition("==")
            pins[re.sub(r"[-_.]+", "-", name).lower()] = version
    return pins


def environment_problems(wanted: dict[str, str], installed: dict[str, str]) -> list[str]:
    """How an installed package list differs from the requirements file (empty when they are equal)."""
    problems = [f"{name} {installed[name]} is installed, {wanted[name]} is required"
                for name in sorted(set(wanted) & set(installed)) if installed[name] != wanted[name]]
    problems += [f"{name} is missing" for name in sorted(set(wanted) - set(installed))]
    problems += [f"{name} {installed[name]} is not in the requirements" for name in sorted(set(installed) - set(wanted))]
    return problems


def _run(argv: list[str], env: dict | None = None) -> None:
    print("+", shlex.join(argv), flush=True)
    subprocess.run(argv, env=env, check=True)


def pinned_uv(work: Path) -> str:
    """Install the pinned uv with the image's uv and return its path, so every pod builds with one version."""
    tools = work / "uv"
    _run(["uv", "venv", str(tools)])
    _run(["uv", "pip", "install", "--python", str(tools / "bin" / "python"), UV_PIN])
    return str(tools / "bin" / "uv")


def ensure_environment(work: Path, uv: str, record: dict) -> Path:
    """Build the Python environment and return its interpreter. Exits unless it equals the requirements."""
    requirements = Path(REMOTE) / REQUIREMENTS
    python = work / "venv" / "bin" / "python"
    env = {**os.environ, "UV_PYTHON_PREFERENCE": "only-managed"}
    _run([uv, "venv", "--python", PYTHON, str(work / "venv")], env)
    _run([uv, "pip", "sync", "--python", str(python), str(requirements)], env)
    listed = subprocess.run([uv, "pip", "list", "--python", str(python), "--format", "json"], env=env, check=True,
                            capture_output=True, text=True).stdout
    installed = {re.sub(r"[-_.]+", "-", p["name"]).lower(): p["version"] for p in json.loads(listed)}
    record["environment"] = {
        "uv": subprocess.run([uv, "--version"], capture_output=True, text=True).stdout.strip(),
        "python": subprocess.run([str(python), "-VV"], capture_output=True, text=True).stdout.strip(),
        "packages": len(installed), "requirements_sha256": _sha256(str(requirements))}
    problems = environment_problems(read_requirements(requirements), installed)
    if problems:
        raise SystemExit("the environment differs from the requirements: " + "; ".join(problems))
    return python


def verify_shards(path: Path, wanted: dict[str, str], pool_map=map) -> int:
    """Check every weight shard of a snapshot against its SHA-256. Returns the number checked."""
    names = sorted(wanted)
    digests = dict(zip(names, pool_map(_sha256, [str(path / n) for n in names])))
    bad = [n for n in names if digests[n] != wanted[n]]
    if bad:
        raise SystemExit(f"sha256 mismatch for {', '.join(bad)}")
    return len(names)


def pod_fetch(args) -> int:
    """Download one model's pinned weights, config and tokenizer, and verify the shards."""
    from concurrent.futures import ProcessPoolExecutor

    from huggingface_hub import snapshot_download

    model = json.loads(Path(args.plan).read_text())["workloads"][args.workload]
    # A consolidated original/ checkpoint, if the repo has one, is skipped.
    path = Path(snapshot_download(model["hf_model"], revision=model["hf_revision"],
                                  allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
                                  ignore_patterns=["original/*"], max_workers=8))
    with ProcessPoolExecutor(8) as pool:
        count = verify_shards(path, model["weights_sha256"], pool.map)
    print(f"{path} ({count} shards verified)")
    return 0


def ensure_weights(work: Path, uv: str, plan_name: str, workload: str) -> None:
    """Download and verify one model's weights with the same downloader versions as ``modal_tp_decode.py``."""
    python = work / "fetch-venv" / "bin" / "python"
    env = {**os.environ, "UV_PYTHON_PREFERENCE": "only-managed"}
    _run([uv, "venv", "--python", PYTHON, str(work / "fetch-venv")], env)
    _run([uv, "pip", "install", "--python", str(python), *FETCH_PINS], env)
    _run([str(python), str(Path(__file__).resolve()), "pod-fetch", "--plan", f"{REMOTE}/{plan_name}",
          "--workload", workload], fetch_env(work))


def fetch_env(work: Path) -> dict:
    """The download's environment. Its HF_HOME is the runner's, so the runner finds what was downloaded."""
    return {**os.environ, "HF_HOME": f"{work}/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1"}


def runner_env(work: Path) -> dict:
    """The runner's environment: the pod's copy of the weights and no network, as ``modal_tp_decode.py`` sets it."""
    return {**os.environ, "HF_HOME": f"{work}/huggingface", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def harness_command(python: str, plan_name: str, device: str, workload: str, order: str, placement: str,
                    out: Path, profiles: Path) -> list[str]:
    """The runner's command line, the same arguments ``modal_tp_decode.py`` passes."""
    return [python, f"{REMOTE}/measure_tp_decode.py", "--plan", f"{REMOTE}/{plan_name}", "--device", device,
            "--workload", workload, "--out", str(out), "--profile-dir", str(profiles), "--order", order,
            "--placement", placement]


def host_facts() -> dict:
    """What the host gives this pod, for the pod's record. A fact that cannot be read is None."""
    facts = {"cpu_count": os.cpu_count()}
    for key, path, field in (("dev_shm_bytes", "/dev/shm", "total"), ("disk_free_bytes", WORK, "free")):
        try:
            facts[key] = getattr(shutil.disk_usage(path), field)
        except OSError:
            facts[key] = None
    try:
        facts["memory_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError):
        facts["memory_bytes"] = None
    for key in ("cpu.max", "memory.max"):
        try:
            facts[f"cgroup_{key.replace('.', '_')}"] = Path("/sys/fs/cgroup", key).read_text().strip()
        except OSError:
            facts[f"cgroup_{key.replace('.', '_')}"] = None
    try:
        listed = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=60).stdout
        facts["gpus"] = listed.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        facts["gpus"] = None
    return facts


def start_guard(work: Path, minutes: float, idle_minutes: float, marker: Path) -> subprocess.Popen:
    """Start the process that deletes this pod, in its own session so that it outlives the run."""
    with open(work / "guard.log", "ab") as log:
        return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "pod-guard", "--minutes",
                                 str(minutes), "--idle-minutes", str(idle_minutes), "--marker", str(marker)],
                                start_new_session=True, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT)


def run_smoke(python: Path, work: Path, plan_name: str, workload: str) -> dict:
    """Run the one-GPU checks in the runner's environment and return their results."""
    out = work / "smoke.json"
    command = [str(python), str(Path(__file__).resolve()), "pod-smoke", "--plan", f"{REMOTE}/{plan_name}",
               "--workload", workload, "--out", str(out)]
    print("+", shlex.join(command), flush=True)
    note = "no result was written"
    try:
        subprocess.run(command, env=runner_env(work), timeout=900)
    except (OSError, subprocess.SubprocessError) as exc:
        note = repr(exc)[:300]
    try:  # the checks write their results one by one, so a process that hangs at its end loses none
        return json.loads(out.read_text())
    except (OSError, ValueError):
        return {"the one-GPU checks ran": {"ok": False, "detail": note}}


def pod_run(args) -> int:
    """On the pod: start the guard, build the environment, fetch the weights, measure, and leave an exit code."""
    work = Path(WORK)
    results = work / "results"
    results.mkdir(parents=True, exist_ok=True)
    try:
        os.setsid()  # its own session, so the end of the SSH session that started it cannot reach it
    except OSError:
        pass
    marker = results / f"{args.run_name}.exit_code"
    if args.guard_minutes > 0:  # 0 starts no guard. runware_tp_decode.py passes 0 and limits the run itself
        guard = start_guard(work, args.guard_minutes, args.idle_minutes, marker)
        sleep(1)
        if guard.poll() is not None:
            raise SystemExit("the guard that deletes this pod did not start, see guard.log")
    (work / f"{args.run_name}.pid").write_text(f"{os.getpid()}\n")  # the launcher takes this file as "started"
    record = {"run": args.run_name, "started_utc": _utc(), "host": host_facts(), "seconds": {}}
    step, began = "environment", monotonic()
    try:
        uv = pinned_uv(work)
        python = ensure_environment(work, uv, record)
        record["seconds"][step] = round(monotonic() - began, 1)
        step, began = "weights", monotonic()
        ensure_weights(work, uv, args.plan_name, args.workload)
        record["seconds"][step] = round(monotonic() - began, 1)
        if args.smoke:
            record["smoke"] = run_smoke(python, work, args.plan_name, args.workload)
        step, began = "measurement", monotonic()
        profiles = work / "profiles" / args.run_name
        profiles.mkdir(parents=True, exist_ok=True)
        command = harness_command(str(python), args.plan_name, args.device, args.workload, args.order,
                                  args.placement, results / args.run_name, profiles)
        print("+", shlex.join(command), flush=True)
        code = subprocess.run(command, env=runner_env(work)).returncode
        record["seconds"][step] = round(monotonic() - began, 1)
    except (Exception, SystemExit) as exc:  # whatever went wrong, the launcher must still get an exit code
        code = FAILED[step]
        record["error"] = f"{step}: {exc!r}"
        print(f"{step} failed: {exc!r}", flush=True)
    record.update({"finished_utc": _utc(), "exit_code": code})
    (results / args.run_name).mkdir(parents=True, exist_ok=True)
    (results / f"{args.run_name}.pod-side.json").write_text(json.dumps(record, indent=1) + "\n")
    marker.write_text(f"{code}\n")  # written last: the launcher and the guard wait for it
    return code


def pod_smoke(args) -> int:
    """On a rehearsal pod, in the runner's environment: what one GPU can show of what the runner needs."""
    model = json.loads(Path(args.plan).read_text())["workloads"][args.workload]
    checks = {}

    def check(name: str, function) -> None:
        try:
            checks[name] = {"ok": True, "detail": str(function())[:300]}
        except Exception as exc:
            checks[name] = {"ok": False, "detail": repr(exc)[:300]}
        Path(args.out).write_text(json.dumps(checks, indent=1) + "\n")
        print(f"{name}: {checks[name]}", flush=True)

    def gpu() -> str:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is False")
        return f"{torch.cuda.get_device_name(0)}, torch {torch.__version__}"

    def energy() -> str:
        import pynvml

        pynvml.nvmlInit()
        return f"{pynvml.nvmlDeviceGetTotalEnergyConsumption(pynvml.nvmlDeviceGetHandleByIndex(0))} mJ"

    def weights() -> str:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(model["hf_model"], "config.json", revision=model["hf_revision"])

    def generate() -> str:
        import vllm

        dtype = {"fp16": "float16", "bf16": "bfloat16"}[model["precision"]]
        llm = vllm.LLM(model=model["hf_model"], revision=model["hf_revision"],
                       tokenizer_revision=model["hf_revision"], dtype=dtype, seed=0, tensor_parallel_size=1,
                       max_model_len=1024)
        outputs = llm.generate(["The capital of France is"], vllm.SamplingParams(max_tokens=8, temperature=0.0))
        return f"{len(outputs[0].outputs[0].token_ids)} tokens"

    check("torch sees the GPU", gpu)
    check("NVML reads the board's energy counter", energy)
    check("the weights are found offline", weights)
    check("vLLM generates on one GPU", generate)
    return 0 if all(result["ok"] for result in checks.values()) else 1


def delete_self() -> int:
    """Delete the pod this process runs in, with the pod's own API key. Used by the guard."""
    env = dict(os.environ)
    try:  # an SSH session does not inherit the container's environment, so read it from PID 1
        for item in Path("/proc/1/environ").read_bytes().split(b"\0"):
            name, found, value = item.decode("utf-8", "replace").partition("=")
            if found:
                env.setdefault(name, value)
    except OSError:
        pass
    pod_id, key = env.get("RUNPOD_POD_ID"), env.get("RUNPOD_API_KEY")
    if not pod_id or not key:
        print("this pod has no RUNPOD_POD_ID or RUNPOD_API_KEY, so it cannot delete itself", flush=True)
        return 1
    status, body = ask(Api(key), "DELETE", f"/pods/{pod_id}")
    print(f"{_utc()} asked RunPod to delete pod {pod_id}: HTTP {status} {json.dumps(body)[:200]}", flush=True)
    if status in (204, 404):
        return 0
    code = 1
    for command in (["runpodctl", "remove", "pod", pod_id], ["runpodctl", "pod", "delete", pod_id]):
        try:  # the image's own tool, whose command for this differs between its versions
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"{shlex.join(command)}: {exc!r}", flush=True)
            continue
        print(f"{shlex.join(command)}: exit {result.returncode} {(result.stdout + result.stderr).strip()[-200:]}",
              flush=True)
        code = result.returncode
        if code == 0:
            break
    return code


def pod_guard(args) -> int:
    """Delete this pod at the time limit, or sooner once the run has been finished for ``--idle-minutes``."""
    deadline, finished = monotonic() + args.minutes * 60, False
    marker = Path(args.marker) if args.marker else None
    while monotonic() < deadline:
        if marker is not None and not finished and marker.exists():
            finished, deadline = True, min(deadline, monotonic() + args.idle_minutes * 60)
        sleep(max(0.0, min(30.0, deadline - monotonic())))
    if args.once:  # a rehearsal, which wants the answer and deletes the pod from outside if this fails
        return delete_self()
    while delete_self():  # until RunPod takes the request, because nothing else may be left to stop this pod
        sleep(60)
    return 0


# --------------------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def chosen(sub):
        sub.add_argument("--pilot", action="store_true", help="pilot-plan.json, into pilot-runs/")
        sub.add_argument("--rehearse", action="store_true",
                         help="one GPU per pod, into rehearsal-runs/: checks the path, measures nothing")
        sub.add_argument("--devices", default="", help="comma-separated plan devices (default: all)")
        sub.add_argument("--workloads", default="", help="comma-separated plan workloads (default: all)")
        sub.add_argument("--repeats", type=int, default=0, help="pods per (device, model) (default: the plan's)")
        sub.add_argument("--only", default="", help="comma-separated repeat numbers to run")
        sub.add_argument("--label", default="")
        sub.add_argument("--boot-minutes", type=int, default=20, help="wait this long for a new pod's SSH")
        sub.add_argument("--max-minutes", type=int, default=None,
                         help="delete a pod this long after its setup starts, finished or not (default: 300, "
                              "and 45 for a rehearsal)")
        sub.add_argument("--fetch-minutes", type=int, default=10, help="spend at most this long copying a run")

    chosen(commands.add_parser("plan", help="list the pods, live stock and a cost bound (creates nothing)"))
    run = commands.add_parser("run", help="create the pods and measure (needs --spend)")
    chosen(run)
    run.add_argument("--spend", action="store_true", help="really create pods, which costs money")
    run.add_argument("--data-centers", default="", help="comma-separated RunPod data centers (default: any)")
    run.add_argument("--wait-minutes", type=int, default=0, help="wait this long for stock before giving up")
    run.add_argument("--disk-gb", type=int, default=250, help="pod disk, for the environment and the weights")
    run.add_argument("--ssh-key", default="", help="private key file (default: ssh's own identities)")
    sweep = commands.add_parser("sweep", help=f"list pods named {PREFIX}*")
    sweep.add_argument("--delete", action="store_true",
                       help="delete every listed pod, including one that is still measuring")
    collect = commands.add_parser("collect", help="fetch a finished run from a pod that is still up, then delete it")
    collect.add_argument("pod")
    collect.add_argument("run")
    collect.add_argument("--pilot", action="store_true")
    collect.add_argument("--rehearse", action="store_true")
    collect.add_argument("--keep", action="store_true",
                         help="do not delete the pod (it still deletes itself half an hour after its run finished)")
    collect.add_argument("--fetch-minutes", type=int, default=10)
    collect.add_argument("--ssh-key", default="")

    pod = commands.add_parser("pod-run")  # the three pod-* commands run on the pod
    for name in ("device", "workload", "order", "placement", "plan-name", "run-name"):
        pod.add_argument(f"--{name}", required=True)
    pod.add_argument("--guard-minutes", type=float, required=True)
    pod.add_argument("--idle-minutes", type=float, required=True)
    pod.add_argument("--smoke", action="store_true")
    for name in ("pod-fetch", "pod-smoke"):
        pod = commands.add_parser(name)
        pod.add_argument("--plan", required=True)
        pod.add_argument("--workload", required=True)
    pod.add_argument("--out", required=True)
    pod = commands.add_parser("pod-guard")
    pod.add_argument("--minutes", type=float, required=True)
    pod.add_argument("--idle-minutes", type=float, default=0.0)
    pod.add_argument("--marker", default="")
    pod.add_argument("--once", action="store_true")

    args = parser.parse_args(argv)
    if args.command in ("plan", "run") and args.max_minutes is None:
        args.max_minutes = 45 if args.rehearse else 300
    handlers = {"plan": cmd_plan, "run": cmd_run, "sweep": cmd_sweep, "collect": cmd_collect, "pod-run": pod_run,
                "pod-fetch": pod_fetch, "pod-smoke": pod_smoke, "pod-guard": pod_guard}
    code = handlers[args.command](args)
    if args.command == "pod-smoke":  # vLLM can hang when its process ends, and the results are already written
        sys.stdout.flush()
        os._exit(code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
