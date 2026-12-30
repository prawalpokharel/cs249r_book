"""Run part C's sessions on RunPod: one single-GPU pod per session.

    python launch_runpod.py plan                          # no pod: jobs, live stock and price, balance, cost bound
    python launch_runpod.py run --spend                   # every RunPod session plan.json still needs
    python launch_runpod.py run --spend --pilot           # the pilot pods, into pilot-runs/
    python launch_runpod.py run --spend --devices l4 --smoke
    python launch_runpod.py sweep [--delete]              # pods this launcher left behind
    python launch_runpod.py collect POD RUN               # a finished run, after a lost connection

Nothing is created without --spend. Pods run one after another. A pod whose GPU is out
of stock is skipped. The launcher stops at the first pod the balance cannot cover, the
first pod RunPod refuses, and the first session that does not finish cleanly.
A session of the plan ends at its first result when that result shows a GPU an earlier
counted session measured. It is recorded as a repeat, and its pod is deleted.
Smoke runs and runs with another pass count than plan.json's are trials: one pod per
device and cloud, into pilot-runs/, so they never use a session of the plan.

Each pod uses plan.json's base image (the CUDA devel image Runware also builds on),
one GPU of the device's expected NVML name, which RunPod uses as its GPU type id, and
the session's cloud (SECURE or COMMUNITY). The host must report CUDA 12.9 or newer,
the version of the pinned libraries (--min-cuda).

On the pod:
- container/pod-start.sh is the main process. It starts sshd with the account's keys
  (startSsh puts them in PUBLIC_KEY) and is the guard: the pod is created with restarts
  NEVER and terminateOnExit, so RunPod terminates the pod when the script exits. It exits
  at the pod's creation plus its time limit, or 20 minutes after the run finished when
  nobody fetched it.
- stopAt is set ten minutes after the time limit, in case the script itself hangs. That
  hard cap is what the balance must cover before the pod is created.
- The launcher uploads grid.py, plan.json, suite/ and container/ to the folder the
  Dockerfile uses, then starts container/pod-run.sh detached. That runs
  container/setup.sh as the Dockerfile does, then `python -m suite.run session`, and
  writes an exit code.
- The salt for GPU hashes (launchlib.salt) reaches the run through the standard input
  of the SSH command that starts it. It is never on a command line or in the pod's
  environment at creation.

The launcher deletes the pod once the files are local, or after the time limit, also
when it is interrupted or its terminal closes. The only pod it leaves on purpose is
one whose run finished cleanly and whose files could not be copied: `collect` copies
them later, and the pod's guard ends it 20 minutes after the run finished.

A pod is created only when the RunPod balance covers its hard cap. B200 pods
run first and L4 pods last. The launcher needs the standard library, ``ssh``, a RunPod
API key (RUNPOD_API_KEY, or the one runpodctl keeps in ~/.runpod/config.toml) and an
SSH key registered with the account.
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
import signal
import subprocess
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from time import monotonic, sleep

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import grid  # noqa: E402
import launchlib  # noqa: E402

API = "https://api.runpod.io/v2"
PREFIX = "mlsysim-c-"
REMOTE = "/opt/mlsysim-c/kernels"  # where the Dockerfile puts the same files
WORK = "/root/mlsysim-c-work"
START_SCRIPT = HERE / "container" / "pod-start.sh"
RUN_SCRIPT = "container/pod-run.sh"
# B200 first and L4 last, so the balance check never blocks an expensive pod late in a launch.
DEVICE_ORDER = ("b200", "b300", "h200", "h100", "a100", "l4")
CLOUD_ORDER = ("SECURE", "COMMUNITY")
# The pilot: an L4 session of one full pass, and a B200 smoke run for the Blackwell path.
PILOT_JOBS = ({"device": "l4", "cloud": "SECURE", "passes": 1, "smoke": False},
              {"device": "b200", "cloud": "SECURE", "passes": 1, "smoke": True})
LIMIT_MINUTES = 120
SMOKE_LIMIT_MINUTES = 45
IDLE_MINUTES = 20
NO_RUN_MINUTES = 30  # the pod's guard ends a pod that started no run by then (a launcher that died early)
NO_DIRECT_MINUTES = 3  # a RUNNING pod with no direct SSH address after this has none to come
STOP_AT_MARGIN_MINUTES = 10
SETUP_HOURS, PASS_HOURS, SMOKE_HOURS = 0.25, 1 / 3, 0.25  # PLAN-C.md: 15 min setup, 20 min per pass
STARTED = "mlsysim-c-run-started"
POLL_SECONDS = 60
FAILED_SETUP = 64
SIGNALS = tuple(getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, name))
SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", f"UserKnownHostsFile={os.devnull}",
               "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30")
LOG_FILES = ("run.log", "guard.log", "apt-versions.txt", "pip-freeze.txt", "babelstream-build.txt")


class PodError(RuntimeError):
    """A pod could not be created, reached, or used."""

    refused = False  # True when RunPod gave a clear no to a create request
    no_stock = False  # True when the GPU was out of stock, so no pod was asked for


def say(*parts) -> None:
    """Print a progress line. A closed terminal must not stop the cleanup that follows."""
    try:
        print(*parts, flush=True)
    except (OSError, ValueError):
        pass


def _utc(when: datetime | None = None) -> str:
    return (when or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- RunPod API


class Api:
    """RunPod's REST API (https://api.runpod.io/v2/openapi.json). Returns (HTTP status, decoded body)."""

    def __init__(self, key: str, base: str = ""):
        self._key, self.base = key, base or API

    def call(self, method: str, path: str, body: dict | None = None) -> tuple[int, object]:
        request = urllib.request.Request(
            self.base + path, method=method, data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                     "Accept": "application/json", "User-Agent": "mlsysim-kernels"})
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


def stock(api, gpu_id: str, cloud: str, min_cuda: str) -> dict:
    """Price and stock of one GPU of this type on one cloud, on hosts with CUDA min_cuda or newer."""
    query = urllib.parse.urlencode({"include": "AVAILABILITY", "product": "POD", "cloud": cloud, "count": 1,
                                    **({"minCudaVersion": min_cuda} if min_cuda else {})})
    status, gpu = ask(api, "GET", f"/catalog/gpus/{urllib.parse.quote(gpu_id)}?{query}")
    price_key = cloud.lower()
    if status != 200 or not isinstance(gpu, dict) or not (gpu.get("price") or {}).get(price_key):
        return {"known": False, "detail": f"RunPod's catalog answered {status} for {gpu_id!r} on {cloud}"}
    centers = {c["id"]: c.get("availability") for c in gpu.get("dataCenters") or []
               if c.get("availability") not in (None, "NONE")}
    return {"known": True, "per_gpu_hour": float(gpu["price"][price_key]),
            "available": gpu.get("availability") not in (None, "NONE"), "availability": gpu.get("availability"),
            "data_centers": centers}


def balance(api) -> tuple[float | None, str]:
    status, body = ask(api, "GET", "/billing/balance")
    if status == 200 and isinstance(body, dict) and "balanceAmount" in body:
        return float(body["balanceAmount"]), str(body.get("billingMode", "PREPAID")).upper()
    return None, f"RunPod answered {status}"


def cap_minutes(job: dict) -> int:
    """The longest a pod can bill: its time limit, then stopAt as the backstop."""
    return job["limit_minutes"] + STOP_AT_MARGIN_MINUTES


def funds_problem(api, found: dict, minutes: float) -> str:
    """Why a pod must not be created for lack of funds, or "" when the balance covers ``minutes`` of it."""
    if not found.get("known"):
        return "RunPod's price for this pod could not be read, so its cost bound is unknown"
    need = found["per_gpu_hour"] * minutes / 60
    amount, mode = balance(api)
    if amount is None:
        return f"the account balance could not be read ({mode})"
    if mode == "PREPAID" and amount < need:
        return (f"the balance of ${amount:.2f} does not cover this pod's {minutes:g}-minute cap (${need:.2f}). "
                "Add funds first.")
    return ""


def start_script() -> str:
    return START_SCRIPT.read_text()


def pod_body(plan: dict, job: dict, name: str, disk_gb: int, data_centers: list[str], min_cuda: str,
             now: datetime | None = None) -> dict:
    """The pod request: plan.json's base image and one GPU, sshd and the guard from pod-start.sh."""
    gpu_id = plan["devices"][job["device"]]["names"][0]
    now = now or datetime.now(timezone.utc)
    end = now + timedelta(minutes=job["limit_minutes"])
    gpu = {"id": gpu_id, "count": 1}
    if min_cuda:
        gpu["minCudaVersion"] = min_cuda
    body = {"name": PREFIX + name, "image": plan["container"]["base_image"], "cloud": job["cloud"], "gpu": gpu,
            "disk": disk_gb, "ports": ["22/tcp"], "startSsh": True,
            "entrypoint": ["/bin/bash", "-c"], "cmd": [start_script()],
            "env": {"MLSYSIM_C_END_EPOCH": str(int(end.timestamp())), "MLSYSIM_C_IDLE_MINUTES": str(IDLE_MINUTES),
                    "MLSYSIM_C_NO_RUN_MINUTES": str(NO_RUN_MINUTES)},
            "restarts": {"policy": "NEVER", "terminateOnExit": True},
            "stopAt": _utc(end + timedelta(minutes=STOP_AT_MARGIN_MINUTES))}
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


def delete_pod(api, pod_id: str, tries: int = 20, wait: float = 15) -> bool:
    """Delete a pod and confirm it is gone, trying for about five minutes. False means it may still be running."""
    for attempt in range(tries):
        status, _body = ask(api, "DELETE", f"/pods/{pod_id}")
        state = "GONE" if status == 404 else pod_state(api, pod_id)
        if state == "GONE" or (status == 204 and state is None):
            return True
        if attempt + 1 < tries:
            say(f"deleting pod {pod_id}: RunPod answered {status} and the pod is {state}. Trying again.")
            sleep(wait)
    return False


def pods_named(api, name: str, tries: int = 6, wait: float = 10) -> list[str] | None:
    """Ids of the pods with this name, or None when RunPod could not be asked."""
    found = None
    for _ in range(tries):  # RunPod may list a new pod a little after it made it
        status, listing = ask(api, "GET", "/pods")
        pods = listing.get("pods", []) if isinstance(listing, dict) else listing if isinstance(listing, list) else None
        if status == 200 and pods is not None:
            found = [pod["id"] for pod in pods if pod.get("name") == name and pod.get("id")]
            if found:
                break
        sleep(wait)
    return found


def create_pod(api, body: dict) -> dict:
    """Create a pod and return it. Raises PodError otherwise. ``refused`` marks a clear no."""
    status, pod = ask(api, "POST", "/pods", body)
    if status in (200, 201) and isinstance(pod, dict) and pod.get("id"):
        return pod
    shown = {k: v for k, v in body.items() if k != "cmd"}
    error = PodError(f"RunPod did not create the pod ({status}): {json.dumps(pod)[:400]} for {json.dumps(shown)[:300]}"
                     if status else f"no answer from RunPod when creating the pod ({pod})")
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


def wait_for_ssh(api, pod_id: str, key: str, minutes: float, wait: float = 10,
                 no_direct_minutes: float = NO_DIRECT_MINUTES) -> tuple[dict, dict]:
    """Poll until the pod answers a command over its published SSH port. Returns (target, pod).

    The spec's PodSsh.direct is null until the running pod has a public port for
    22/tcp. A pod that reads RUNNING (container healthy) with no direct address for
    `no_direct_minutes` has none to come, as on a Community host without a public
    IP, so the wait ends there and the pod is deleted.
    """
    deadline, refused, running_since = monotonic() + minutes * 60, 0, None
    while monotonic() < deadline:
        status, pod = ask(api, "GET", f"/pods/{pod_id}")
        pod = pod if status == 200 and isinstance(pod, dict) else {}
        if status == 404 or pod.get("status") in ("EXITED", "ERROR", "TERMINATED"):
            raise PodError(f"pod {pod_id} stopped before SSH was up")
        target = _target(pod, key)
        if pod.get("status") == "RUNNING" and not target:
            running_since = running_since if running_since is not None else monotonic()
            if monotonic() - running_since >= no_direct_minutes * 60:
                raise PodError(f"pod {pod_id} has run for {no_direct_minutes:g} minutes with no direct SSH address "
                               "(no public port for 22/tcp)")
        if target:
            result = ssh(target, "true", timeout=40)
            if result.returncode == 0:
                return target, pod
            refused = refused + 1 if b"Permission denied" in result.stderr else 0
            if refused >= 6:  # a minute of refusals: sshd is up and does not accept this key
                raise PodError("the pod refused the SSH key. Register the key with RunPod or pass --ssh-key.")
        sleep(wait)
    raise PodError(f"pod {pod_id} did not answer SSH within {minutes:g} minutes")


def pod_files() -> dict[str, bytes]:
    """The files every pod of one launch gets, read once so a later edit does not reach a later pod."""
    paths = [HERE / "grid.py", HERE / "plan.json"]
    for folder in ("suite", "container"):
        paths += sorted(p for p in (HERE / folder).iterdir()
                        if p.is_file() and not p.name.startswith(".") and p.suffix != ".pyc")
    return {p.relative_to(HERE).as_posix(): p.read_bytes() for p in paths}


def upload(target: dict, files: dict[str, bytes], remote_dir: str) -> None:
    buffer, stamp = io.BytesIO(), int(datetime.now(timezone.utc).timestamp())
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size, member.mtime, member.uname, member.gname = len(data), stamp, "root", "root"
            member.mode = 0o755 if name.endswith(".sh") else 0o644
            tar.addfile(member, io.BytesIO(data))
    remote = shlex.quote(remote_dir)
    result = ssh(target, f"mkdir -p {remote} && tar -C {remote} -xf -", data=buffer.getvalue())
    if result.returncode:
        raise PodError(f"upload failed: {result.stderr.decode('utf-8', 'replace')[-300:]}")


class RepeatedGPU(Exception):
    """The pod's GPU was already measured by a counted session."""

    def __init__(self, gpu_hash: str, session: str):
        super().__init__(f"same GPU as {session}")
        self.gpu_hash = gpu_hash


def _alive(pid_file: str) -> str:
    """A shell test that the process named in a pid file runs. ``kill -0`` alone also passes for a zombie."""
    return (f'p="$(cat {pid_file} 2>/dev/null)"; kill -0 "$p" 2>/dev/null '
            f"&& ! grep -qs '^State:[[:space:]]*Z' \"/proc/$p/status\"")


def session_options(job: dict) -> list[str]:
    options = []
    if job.get("passes"):
        options += ["--passes", str(int(job["passes"]))]
    if job.get("smoke"):
        options.append("--smoke")
    return options


def start_command(job: dict) -> str:
    """The shell line that starts pod-run.sh detached and prints STARTED once it is alive.

    Its first action reads the salt from standard input into the environment, so the
    salt is never part of a command line. The run is one background command with its
    own log, so the SSH session ends at once.
    """
    argv = ["sh", f"{REMOTE}/{RUN_SCRIPT}", job["device"], *session_options(job)]
    work, log, pid = (shlex.quote(p) for p in (WORK, f"{WORK}/run.log", f"{WORK}/run.pid"))
    return ("IFS= read -r MLSYSIM_C_SALT || exit 1; export MLSYSIM_C_SALT; "
            f"mkdir -p {work} || exit 1; rm -f {pid} {shlex.quote(WORK + '/exit_code')}; "
            f"nohup setsid {shlex.join(argv)} > {log} 2>&1 < /dev/null & "
            f"for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do test -s {pid} && break; sleep 1; done; "
            f"{_alive(pid)} && echo {STARTED}")


def start(target: dict, job: dict, salt: str) -> None:
    """Start the pod-side run detached from the SSH session, logging on the pod."""
    result = ssh(target, start_command(job), timeout=90, data=(salt + "\n").encode())
    if result.returncode or STARTED.encode() not in result.stdout:
        raise PodError("could not start the run on the pod: "
                       + (result.stderr.decode("utf-8", "replace")[-300:] or "it ended at once"))


def poll_command() -> str:
    """The shell line that says whether the pod-side run has finished, is alive, or ended without an exit code.

    A live run also reports its GPU's hash once the first pass's env result is written.
    """
    marker, log, pid = (shlex.quote(p) for p in (f"{WORK}/exit_code", f"{WORK}/run.log", f"{WORK}/run.pid"))
    code = f'echo "mlsysim-c-exit=$(cat {marker})"'
    find = ("sed -n 's/.*\"gpu_hash_start\": *\"\\([0-9a-f]*\\)\".*/\\1/p' "
            f"{shlex.quote(WORK + '/results/pass1')}/*_env.json 2>/dev/null | head -n 1")
    gpu = f'g="$({find})"; test -n "$g" && echo "mlsysim-c-gpu=$g"'  # the result file has no newline at its end
    return (f"if test -s {marker}; then {code}; "
            f"elif {_alive(pid)}; then {gpu}; echo mlsysim-c-alive; tail -n 1 {log} 2>/dev/null; "
            f"else sleep 3; if test -s {marker}; then {code}; else echo mlsysim-c-dead; fi; fi")


def wait_done(api, pod_id: str, target: dict, label: str, minutes: float,
              poll_seconds: float = POLL_SECONDS, known: dict[str, str] | None = None) -> tuple[int | None, str]:
    """(exit code, "") once the run has written its code, or (None, why) when it will not or did not in time.

    ``known`` maps the GPU hashes of counted sessions to those sessions. RepeatedGPU is
    raised when the live run reports one of them.
    """
    poll = poll_command()
    deadline, misses, shown = monotonic() + minutes * 60, 0, None
    while True:
        result = ssh(target, poll, timeout=60)
        text = result.stdout.decode("utf-8", "replace")
        tag = re.search(r"^mlsysim-c-(exit=(-?\d+)|alive|dead)[ \t]*$", text, re.M) if result.returncode == 0 else None
        if tag and tag.group(2):
            return int(tag.group(2)), ""
        if tag and tag.group(1) == "dead":
            return None, "the run on the pod ended without an exit code"
        if tag:
            gpu = re.search(r"^mlsysim-c-gpu=([0-9a-f]+)[ \t]*$", text[:tag.start()], re.M)
            if gpu and gpu.group(1) in (known or {}):
                raise RepeatedGPU(gpu.group(1), known[gpu.group(1)])
            misses, line = 0, text[tag.end():].strip()
            if line and line != shown:
                say(f"  {label}: {line[-160:]}")
                shown = line
        else:
            misses += 1
            if misses % 10 == 0 and pod_state(api, pod_id) in ("GONE", "EXITED", "ERROR"):
                return None, "the pod is gone"
        if monotonic() >= deadline:
            return None, f"the run was not finished after {minutes:g} minutes"
        sleep(poll_seconds)


def safe_members(raw: bytes, top: str) -> dict[str, bytes]:
    """Regular files under ``top/`` in a tar, keyed by their path below it. Anything else is refused."""
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for member in tar.getmembers():
            path = PurePosixPath(member.name)
            parts = [p for p in path.parts if p not in ("", ".")]
            if path.is_absolute() or ".." in parts:
                raise ValueError(f"unsafe path in the pod's tar: {member.name!r}")
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"not a regular file in the pod's tar: {member.name!r}")
            if not parts or parts[0] != top or len(parts) < 2:
                continue
            files["/".join(parts[1:])] = tar.extractfile(member).read()
    return files


def fetch(target: dict, run_dir: Path, minutes: float, required: bool = True) -> dict:
    """Copy the session's results into run_dir and the pod's logs into run_dir/pod. Returns what was fetched."""
    deadline = monotonic() + minutes * 60
    fetched = {"result_files": [], "logs": [], "problems": []}
    files = None
    while True:
        result = ssh(target, f"tar -C {shlex.quote(WORK)} -cf - results", timeout=max(30.0, deadline - monotonic()))
        problem = result.stderr.decode("utf-8", "replace")[-300:] or f"ssh exit code {result.returncode}"
        if result.returncode == 0:
            try:
                files = safe_members(result.stdout, "results")
            except (tarfile.TarError, ValueError) as exc:
                problem = repr(exc)
        if files is not None:
            break
        if not required or monotonic() + 20 >= deadline:
            if required:
                raise PodError(f"could not copy the session's files from the pod: {problem}")
            fetched["problems"].append(f"results: {problem}")
            files = {}
            break
        say(f"  copying the session's files failed ({problem.strip()[-120:]}). Trying again.")
        sleep(20)
    try:
        for name, data in files.items():
            path = run_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (run_dir / "pod").mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PodError(f"could not write the session's files here: {exc!r}") from exc
    fetched["result_files"] = sorted(files)
    for name in LOG_FILES:
        result = ssh(target, f"cat {shlex.quote(WORK + '/' + name)}", timeout=120)
        if result.returncode == 0:
            (run_dir / "pod" / name).write_bytes(result.stdout)
            fetched["logs"].append(name)
        elif name == "run.log":
            fetched["problems"].append("run.log was not copied")
    return fetched


# --------------------------------------------------------------------------- jobs


def order_key(job: dict) -> tuple:
    device = job["device"]
    rank = DEVICE_ORDER.index(device) if device in DEVICE_ORDER else len(DEVICE_ORDER)
    cloud = CLOUD_ORDER.index(job["cloud"]) if job["cloud"] in CLOUD_ORDER else len(CLOUD_ORDER)
    return rank, cloud


def plan_jobs(plan: dict, pilot: bool, devices: list[str], cloud: str, smoke: bool, passes: int,
              base: Path | None = None) -> list[dict]:
    """One dict per pod, in launch order."""
    if pilot:
        jobs = [dict(job) for job in PILOT_JOBS]
    else:
        jobs = []
        for need in launchlib.sessions_needed(plan, "runpod", base):
            jobs += [{"device": need["device"], "cloud": need["cloud"] or "SECURE", "passes": 0, "smoke": False}
                     for _ in range(need["to_run"])]
    unknown = sorted(set(devices) - set(plan["devices"]))
    if unknown:
        raise SystemExit(f"not in plan.json: {', '.join(unknown)}")
    jobs = [j for j in jobs if (not devices or j["device"] in devices) and (not cloud or j["cloud"] == cloud)]
    if not pilot and (smoke or passes not in (0, plan["passes"])):  # a trial: one pod per device and cloud
        jobs = list({(j["device"], j["cloud"]): j for j in jobs[::-1]}.values())[::-1]
    for job in jobs:
        if smoke:
            job["smoke"] = True
        if passes:
            job["passes"] = passes
        job["limit_minutes"] = SMOKE_LIMIT_MINUTES if job["smoke"] else LIMIT_MINUTES
        # Only full sessions of the plan go to runs/.
        job["pilot"] = pilot or job["smoke"] or job["passes"] not in (0, plan["passes"])
        job["gpu_id"] = plan["devices"][job["device"]]["names"][0]
    return sorted(jobs, key=order_key)


def expected_hours(job: dict, plan: dict) -> float:
    """PLAN-C.md's budget for one pod."""
    if job["smoke"]:
        return SMOKE_HOURS
    return SETUP_HOURS + PASS_HOURS * (job["passes"] or plan["passes"])


def cost_bound(jobs: list[dict], rates: dict[tuple, float]) -> float:
    """What the jobs cost if every pod ran until its hard cap."""
    return sum(rates[(j["gpu_id"], j["cloud"])] * cap_minutes(j) / 60 for j in jobs)


# --------------------------------------------------------------------------- commands


def cmd_plan(args, api=None) -> int:
    plan = grid.load_plan()
    if not args.pilot:
        print("RunPod sessions in plan.json (device, cloud: planned, counted, to run):")
        for need in launchlib.sessions_needed(plan, "runpod"):
            print(f"  {need['device']}, {need['cloud']}: {need['planned']}, {need['counted']}, {need['to_run']}")
    jobs = plan_jobs(plan, args.pilot, _list(args.devices), args.cloud, args.smoke, args.passes)
    where = "pilot-runs" if args.pilot else "runs"
    print(f"{len(jobs)} pod(s), one after another, into {where}/:")
    for job in jobs:
        print(f"  {job['device']} on {job['cloud']} ({job['gpu_id']}), cap {cap_minutes(job)} min"
              + (", smoke" if job["smoke"] else "") + (f", {job['passes']} pass(es)" if job["passes"] else "")
              + (", into pilot-runs/" if job["pilot"] and not args.pilot else ""))
    if not jobs:
        return 0
    try:
        api = api or Api(api_key())
    except SystemExit as exc:
        print(f"stock and prices were not checked ({exc})")
        return 0
    rates, missing = {}, False
    for gpu_id, cloud in dict.fromkeys((j["gpu_id"], j["cloud"]) for j in jobs):
        found = stock(api, gpu_id, cloud, args.min_cuda)
        if not found["known"]:
            print(f"{gpu_id} on {cloud}: {found['detail']}")
            missing = True
            continue
        rates[(gpu_id, cloud)] = found["per_gpu_hour"]
        centers = ", ".join(f"{c} ({str(a).lower()})" for c, a in sorted(found["data_centers"].items())) or "none now"
        print(f"{gpu_id} on {cloud}: ${found['per_gpu_hour']:.2f} per hour on hosts with CUDA "
              f"{args.min_cuda or 'any'}+, availability {found['availability']}. In stock: {centers}.")
    if not missing:
        expected = sum(rates[(j["gpu_id"], j["cloud"])] * expected_hours(j, plan) for j in jobs)
        print(f"Expected: ${expected:.2f} at PLAN-C.md's hours per pod. Cost bound: ${cost_bound(jobs, rates):.2f} "
              "if every pod ran until its cap.")
    amount, mode = balance(api)
    print(f"Account balance: ${amount:.2f} ({mode.lower()})." if amount is not None else f"Balance unknown ({mode}).")
    return 0


def _stop(signum, _frame):
    """End the launcher on the first signal and ignore later ones, so that the pod is still deleted."""
    for number in SIGNALS:
        signal.signal(number, signal.SIG_IGN)
    if signum == getattr(signal, "SIGINT", None):
        raise KeyboardInterrupt
    raise SystemExit(128 + signum)


@contextlib.contextmanager
def held_signals():
    """Delay signals while a pod is being deleted, then act on the first one that came."""
    seen = []
    old = {number: signal.signal(number, lambda signum, _frame: seen.append(signum)) for number in SIGNALS
           if signal.getsignal(number) is not signal.SIG_IGN}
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


def _billed(record: dict, created: float | None, ended: float) -> None:
    if created is not None and record.get("pod_cost_per_hour") is not None:
        hours = (ended - created) / 3600
        record["billed_hours_estimate"] = round(hours, 4)
        record["billed_estimate_usd"] = round(hours * float(record["pod_cost_per_hour"]), 4)


def run_job(api, args, plan: dict, job: dict, files: dict[str, bytes], salt: str, state: dict) -> dict:
    """One pod from creation to deletion. Returns its record, which is also written to the run folder.

    Raises PodError only if no create request was sent. ``state`` is what ``clean_up``
    needs, kept by the caller so that it can finish a cleanup a signal cut short.
    """
    waited = 0
    while True:
        found = stock(api, job["gpu_id"], job["cloud"], args.min_cuda)
        if found.get("available", True) and found.get("known"):
            break
        if waited >= args.wait_minutes:
            error = PodError(f"RunPod has no {job['gpu_id']} on {job['cloud']} in stock with CUDA "
                             f"{args.min_cuda or 'any'}+ ({found.get('detail') or found.get('availability')})")
            error.no_stock = found.get("known", False)
            raise error
        say(f"{job['device']}: waiting for stock ({waited} of {args.wait_minutes} minutes)")
        sleep(120)
        waited += 2
    short = funds_problem(api, found, cap_minutes(job))
    if short:
        raise PodError(short)
    run_dir = launchlib.new_run_dir("runpod", job["device"], pilot=job["pilot"])
    body = pod_body(plan, job, run_dir.name, args.disk_gb, _list(args.data_centers), args.min_cuda)
    record = {"provider": "runpod", "device": job["device"], "cloud": job["cloud"], "gpu_type": job["gpu_id"],
              "pilot": bool(job["pilot"]), "smoke": bool(job["smoke"]), "passes": job["passes"] or plan["passes"],
              "limit_minutes": job["limit_minutes"], "image": body["image"], "min_cuda": args.min_cuda,
              "price_per_hour_at_launch": found["per_gpu_hour"], "pod_id": None, "pod_name": body["name"],
              "files_sha256": {n: hashlib.sha256(d).hexdigest() for n, d in files.items()},
              "create_sent_utc": _utc(), "exit_code": None, "status": "failed", "reason": "not started"}
    state.update({"record": record, "run_dir": run_dir, "pod_id": None, "answer": "none", "keep": False,
                  "cleaned": False, "created_at": None})
    launchlib.write_record(run_dir, record)
    try:
        try:
            pod = create_pod(api, body)
        except PodError as exc:
            state["answer"] = "refused" if exc.refused else "none"
            raise
        pod_id = pod["id"]
        state.update({"pod_id": pod_id, "answer": "created", "created_at": monotonic()})
        record.update({"pod_id": pod_id, "start_utc": _utc(), "pod_cost_per_hour": pod.get("cost")})
        say(f"{run_dir.name}: pod {pod_id} created")
        target, pod = wait_for_ssh(api, pod_id, args.ssh_key, args.boot_minutes)
        record.update({"ssh_ready_utc": _utc(), "data_center": pod.get("dataCenterId"),
                       "pod_cost_per_hour": pod.get("cost", record.get("pod_cost_per_hour")),
                       "host_cuda_version": pod.get("cudaVersion"), "pod_gpu": pod.get("gpu")})
        say(f"{run_dir.name}: SSH is up in {record['data_center']} at ${record['pod_cost_per_hour']} per hour")
        upload(target, files, REMOTE)
        try:
            start(target, job, salt)
        except PodError:  # keep the pod's logs, which have the reason
            record["fetched"] = fetch(target, run_dir, 2, required=False)
            raise
        record["run_started_utc"] = _utc()
        # Leave time to copy the files before the pod's guard ends it.
        left = job["limit_minutes"] - args.fetch_minutes - 2 - (monotonic() - state["created_at"]) / 60
        known = {} if job["pilot"] else launchlib.counted_hashes(job["device"], launchlib.RUNS_DIR)
        try:
            code, why = wait_done(api, pod_id, target, run_dir.name, max(1.0, left), known=known)
        except RepeatedGPU as exc:
            code, why = None, str(exc)
            record.update({"stopped_early": True, "gpu_hash": exc.gpu_hash})
        record.update({"finished_utc": _utc(), "exit_code": code, "reason": why})
        if code == FAILED_SETUP:
            record["reason"] = "container/setup.sh failed on the pod (see pod/run.log)"
        if why:
            say(f"{run_dir.name}: {why}")
        # A session that ran has its only copy on the pod until it is fetched.
        ran = code in (0, 1, 2)
        state["keep"] = ran
        record["fetched"] = fetch(target, run_dir, args.fetch_minutes if ran else min(args.fetch_minutes, 3),
                                  required=ran)
        state["keep"] = False
    except PodError as exc:
        record["reason"] = str(exc)
        say(f"{run_dir.name}: {exc}")
    except BaseException:  # Ctrl-C, SIGTERM, a closed terminal: the pod goes, whatever it was doing
        state["keep"] = False
        record["reason"] = "the launcher was interrupted"
        raise
    finally:
        clean_up(api, state, plan)
    return record


def judge(record: dict, run_dir: Path, plan: dict, pilot: bool) -> None:
    """Set the record's status from the fetched results: counted, voided, repeat, or failed when none came."""
    if record.get("stopped_early"):
        record.update(status="repeat", problems=[])
        return
    if not launchlib.result_files(run_dir):
        record["status"] = "failed"
        record["reason"] = record.get("reason") or "no results were fetched"
        return
    base = launchlib.PILOT_DIR if pilot else launchlib.RUNS_DIR
    verdict = launchlib.session_verdict(run_dir, record["device"], record["passes"], plan["units"], base)
    record.update({"status": verdict["status"], "reason": verdict["reason"], "gpu_hash": verdict["gpu_hash"],
                   "problems": verdict["problems"]})
    if record.get("exit_code") not in (0, None) and verdict["status"] == "counted":
        record.update(status="voided", reason=f"the session exited with code {record['exit_code']}")


def clean_up(api, state: dict, plan: dict) -> None:
    """Delete the job's pod, or find it by name when RunPod never answered, then judge and write the record.

    Runs once per job. Signals are held back while it runs.
    """
    if not state or state["cleaned"]:
        return
    with held_signals():
        record, run_dir = state["record"], state["run_dir"]
        pod_id, name = state["pod_id"], record["pod_name"]
        if pod_id is not None and state["keep"]:
            record.update({"deleted": False, "left_for_collect": True})
            say(f"POD {pod_id} WAS LEFT RUNNING. Its session finished and the files could not be copied, so "
                f"deleting it would lose them. Run `python {Path(__file__).name} collect {pod_id} {run_dir.name}` "
                f"once the connection is back. The pod ends itself {IDLE_MINUTES} minutes after its run finished.")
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
        record["end_utc"] = _utc()
        _billed(record, state.get("created_at"), monotonic())
        try:
            judge(record, run_dir, plan, record.get("pilot", False))
        except Exception as exc:  # the record must still be written
            record.update(status="failed", reason=f"judging failed: {exc!r}")
        try:
            launchlib.write_record(run_dir, record)
        except (OSError, ValueError) as exc:
            say(f"{run_dir.name}: the record was not written ({exc!r})")
        if not record["deleted"] and not record.get("left_for_collect") and record.get("found_by_name") != []:
            say(f"A POD NAMED {name} MAY STILL BE RUNNING ({pod_id or 'id unknown'}). Delete it in the RunPod "
                f"console, or run `python {Path(__file__).name} sweep --delete`.")
        state["cleaned"] = True


def cmd_run(args, api=None) -> int:
    plan = grid.load_plan()
    jobs = plan_jobs(plan, args.pilot, _list(args.devices), args.cloud, args.smoke, args.passes)
    if not jobs:
        print("nothing to run")
        return 0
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
    salt = launchlib.salt()
    files = pod_files()
    keep_awake()
    for number in SIGNALS:  # a pod is still deleted after any of these
        if signal.getsignal(number) is not signal.SIG_IGN:
            signal.signal(number, _stop)
    skipped = 0
    for index, job in enumerate(jobs):
        state = {}
        try:
            record = run_job(api, args, plan, job, files, salt, state)
        except PodError as exc:
            say(f"{job['device']} on {job['cloud']}: {exc}")
            if exc.no_stock:
                skipped += 1
                continue
            record = {"status": "failed", "deleted": True}
        except BaseException:  # a signal that cut run_job's own cleanup short
            clean_up(api, state, plan)
            raise
        say(f"{job['device']} on {job['cloud']}: {record.get('status')} {record.get('reason') or ''}".rstrip())
        if record.get("status") == "counted" and record.get("deleted"):
            continue
        if job["pilot"] and record.get("status") in ("counted", "repeat") and record.get("deleted"):
            continue
        say(f"Stopping with {len(jobs) - index - 1} pod(s) not started.")
        return 1
    if skipped:
        say(f"{skipped} pod(s) were skipped for lack of stock. Run again later for them.")
    return 1 if skipped else 0


def cmd_sweep(args, api=None) -> int:
    api = api or Api(api_key())
    status, listing = ask(api, "GET", "/pods")
    pods = listing.get("pods", []) if isinstance(listing, dict) else listing if isinstance(listing, list) else None
    if status != 200 or pods is None:
        raise SystemExit(f"RunPod answered {status}")
    mine = [pod for pod in pods if str(pod.get("name", "")).startswith(PREFIX)]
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


def cmd_collect(args, api=None) -> int:
    """Fetch a finished session from a pod that is still up, judge it, then delete the pod."""
    plan = grid.load_plan()
    run_dir = (launchlib.PILOT_DIR if args.pilot else launchlib.RUNS_DIR) / args.run
    record = launchlib.read_record(run_dir) if run_dir.exists() else {}
    if not record:
        raise SystemExit(f"{run_dir} has no launch record, so this is not a run this launcher started")
    if record.get("pod_id") != args.pod:  # a typo must not overwrite another run's results
        raise SystemExit(f"{args.run} was run on pod {record.get('pod_id')}, not {args.pod}, so nothing was fetched")
    api = api or Api(api_key())
    status, pod = ask(api, "GET", f"/pods/{args.pod}")
    target = _target(pod, args.ssh_key) if status == 200 and isinstance(pod, dict) else None
    if not target:
        raise SystemExit(f"pod {args.pod} has no SSH address (RunPod answered {status})")
    code, why = wait_done(api, args.pod, target, args.run, 0)
    if code is None:
        print(f"{why}. The pod was left as it is.")
        return 1
    try:
        record["fetched"] = fetch(target, run_dir, args.fetch_minutes)
    except PodError as exc:
        print(f"{exc}. The pod was left as it is.")
        return 1
    record.update({"exit_code": code, "collected_utc": _utc(), "left_for_collect": False})
    if not args.keep:
        record["deleted"] = delete_pod(api, args.pod)
        print("pod deleted" if record["deleted"] else f"POD {args.pod} MAY STILL BE RUNNING")
    judge(record, run_dir, plan, bool(args.pilot))
    launchlib.write_record(run_dir, record)
    print(f"{args.run}: exit code {code}, {record['status']} {record.get('reason') or ''}".rstrip())
    return 0 if record.get("deleted", True) else 1


def _list(text: str) -> list[str]:
    return [item for item in (text or "").split(",") if item]


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def chosen(sub):
        sub.add_argument("--pilot", action="store_true", help="the pilot pods, into pilot-runs/")
        sub.add_argument("--devices", default="", help="comma-separated plan.json devices (default: all)")
        sub.add_argument("--cloud", default="", choices=("", "SECURE", "COMMUNITY"), help="only this cloud")
        sub.add_argument("--smoke", action="store_true", help="three points per unit: tests the path, measures little")
        sub.add_argument("--passes", type=int, default=0, help="passes per session (default: plan.json's)")
        sub.add_argument("--min-cuda", default="12.9", help="lowest host CUDA version, '' for any")

    chosen(commands.add_parser("plan", help="list the pods, live stock and a cost bound (creates nothing)"))
    run = commands.add_parser("run", help="create the pods and measure (needs --spend)")
    chosen(run)
    run.add_argument("--spend", action="store_true", help="really create pods, which costs money")
    run.add_argument("--data-centers", default="", help="comma-separated RunPod data centers (default: any)")
    run.add_argument("--wait-minutes", type=int, default=0, help="wait this long for stock before giving up")
    run.add_argument("--disk-gb", type=int, default=80, help="container disk for the image and the environment")
    run.add_argument("--boot-minutes", type=int, default=25, help="wait this long for a new pod's SSH")
    run.add_argument("--fetch-minutes", type=int, default=10, help="spend at most this long copying a session")
    run.add_argument("--ssh-key", default="", help="private key file (default: ssh's own identities)")
    sweep = commands.add_parser("sweep", help=f"list pods named {PREFIX}*")
    sweep.add_argument("--delete", action="store_true", help="delete every listed pod, also one still measuring")
    collect = commands.add_parser("collect", help="fetch a finished session from a pod that is still up")
    collect.add_argument("pod")
    collect.add_argument("run", help="the run folder name the launcher printed")
    collect.add_argument("--pilot", action="store_true")
    collect.add_argument("--keep", action="store_true", help="do not delete the pod")
    collect.add_argument("--fetch-minutes", type=int, default=10)
    collect.add_argument("--ssh-key", default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    handlers = {"plan": cmd_plan, "run": cmd_run, "sweep": cmd_sweep, "collect": cmd_collect}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
