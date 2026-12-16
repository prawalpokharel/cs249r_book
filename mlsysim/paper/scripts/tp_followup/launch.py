#!/usr/bin/env python3
"""Run the follow-up TP decode test on rented pods: one pod per (pod type, run).

    python paper/scripts/tp_followup/launch.py plan --stage run --pod-types A100
    python paper/scripts/tp_followup/launch.py run --spend --stop-usd 1000 --stage run --pod-types A100
    python paper/scripts/tp_followup/launch.py run --spend --stop-usd 1000 --stage l1
    python paper/scripts/tp_followup/launch.py ledger          # the providers' own figures for every pod
    python paper/scripts/tp_followup/launch.py sweep [--delete]
    python paper/scripts/tp_followup/launch.py collect PROVIDER ID JOB --stage run
    python paper/scripts/tp_followup/launch.py scan            # IP addresses in the data folder, before a commit

Stages: ``l1`` (l1-plan.json, a 2x H100 machine, into l1-runs/), ``pilot`` (plan.json,
the 8B configurations at TP 1 and 8, into pilot-runs/) and ``run`` (plan.json, every
configuration, into runs/). Pod types go in the plan's declared order.

The first test's launchers (runpod_tp_decode.py and vast_tp_decode.py) are imported
for their API calls, SSH, upload, guard and weight download, and are not changed.
What this launcher adds, from section 7 of the design:

- H100-A runs on the first test's Vast.ai machines (``VAST_MACHINES``), and every other
  pod type on RunPod Secure Cloud (``PROVIDERS``). Hosts are filtered
  before a pod is created: a CUDA 13 driver and the GPU count. RunPod does not list a
  host's CPU, so the CPU rule of each pod type (``hosts`` in the plan) is checked on
  the pod.
  The pod checks its CPU model, GPUs and driver again before anything is installed.
  A wrong host is deleted at once and is not an attempt.
- On a Mac, ``run --spend`` refuses to start on battery power.
- When no host is in stock, or the provider refuses a create for lack of capacity
  although its list showed stock, the job waits: it checks again every
  ``--poll-minutes`` for up to ``--wait-minutes`` of wall-clock time and only then
  stops the launcher. Any other failed create uses a host try, as before.
  It never moves to another provider.
- Each environment build and the weight download have a 45-minute limit. A pod over
  it is deleted, and the job moves to another data center or machine. That is not
  an attempt either.
- A run that fails after the runner starts gets one repeat on a new pod. A second
  failure stops the launcher.
- The run's summary files are copied first and checked against the manifest. The
  raw traces are copied after them. A failed trace copy is recorded, and the chain
  continues.
- No IP address is written to any record.
- Every pod gets a line in ledger.jsonl with the provider's quoted rate and the
  account balance before and after. ``ledger`` adds what each provider billed. A pod
  is not created when the spend so far plus the pod's cost bound passes ``--stop-usd``.

Nothing is created without ``--spend``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic, sleep
from time import time as wall_clock

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
DATA = SCRIPTS.parent / "data" / "gpu-tp-followup"
sys.path.insert(0, str(SCRIPTS))
import runpod_tp_decode as pods  # noqa: E402  (the first test's launchers, imported and not changed)
import vast_tp_decode as vast  # noqa: E402

REMOTE, WORK = pods.REMOTE, pods.WORK  # fresh pods only, so the first test's layout is reused
PREFIX = "tp-followup-"
# A refused create that means the provider had no capacity left for it. RunPod does not
# document its wording, so any other refusal is treated as before.
NO_CAPACITY = re.compile(r"no longer any|instances? .{0,40}available|not have the resources|could not find any"
                         r"|capacity|out of stock|sold out", re.IGNORECASE)
STAGES = {"l1": ("l1-plan.json", "l1-runs"), "pilot": ("plan.json", "pilot-runs"), "run": ("plan.json", "runs")}
# Every pod type on one provider, so no run of the test moves to another platform. The Vast.ai
# functions are kept for sweeping and billing any instance of ours left there.
PROVIDERS = {"H100-A": ("vast",), "H100-B": ("runpod",), "A100": ("runpod",), "H200": ("runpod",),
             "L1": ("runpod",)}
VAST_GPU = {"H100": "H100 SXM"}
VAST_MACHINES = {"H100-A": (160176, 160308)}  # the first test's H100 machines, the one with its 70B runs first
MAX_MINUTES = {"H100-A": 420, "H100-B": 200, "A100": 150, "H200": 150, "L1": 360}
SETUP_LIMIT_MINUTES = 45
WRONG_HOST, SLOW_SETUP = 75, 76
# Exit codes that count as an attempt. "host" is a crash while reading the host, which is not a wrong host.
FAILED = {"environment": 64, "weights": 65, "host": 69, "measurement": 70, "l1 checks": 71}
LEDGER, BILLED = "ledger.jsonl", "ledger-billed.json"
POD_FIELDS = ("dataCenterId", "gpu", "cpu", "cost", "cudaVersion", "createdAt", "startedAt")  # REST v2 Pod
INSTANCE_FIELDS = tuple(f for f in vast.INSTANCE_FIELDS if f != "public_ipaddr") + ("inet_down",)
# An address may end a sentence ("closed by 203.0.113.9."), but not continue a longer dotted number.
IPV4 = re.compile(r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\w|\.\d)")
# Full or "::"-shortened IPv6 with hex groups on both sides, which leaves names like c10::Error alone.
IPV6 = re.compile(r"(?<![\w:])(?:(?:[0-9a-fA-F]{1,4}:){5,7}[0-9a-fA-F]{1,4}"
                  r"|[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4})*::[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4})*)(?![\w:])")
say, _utc, PodError = pods.say, pods._utc, pods.PodError


def scrub(text: str) -> str:
    """The text with every IPv4 and IPv6 address replaced, for records and logs kept here."""
    return IPV6.sub("<address>", IPV4.sub("<address>", text))


class WrongHost(RuntimeError):
    """The pod's CPU, GPUs or driver are not what the pod type needs."""


class SlowSetup(RuntimeError):
    """An environment build or the weight download ran past its limit."""


# --------------------------------------------------------------------------- hosts


def cpu_key(name: str | None) -> str | None:
    """The model number in a CPU name, equal for /proc/cpuinfo and Vast.ai listings ("8462Y+", "7742")."""
    found = re.search(r"(?<![\w.])(\d{4,5}[A-Z]{0,2}\+?)(?!\w)", (name or "").upper())
    return found.group(1) if found else None


def cpu_vendor(name: str | None) -> str:
    upper = (name or "").upper()
    return "amd" if "AMD" in upper or "EPYC" in upper else "intel" if "INTEL" in upper or "XEON" in upper else "other"


def xeon_generation(name: str | None) -> str | None:
    """The generation digit of a Xeon Scalable model number: 4 for the 8462Y+, 5 for the 8568Y+."""
    digits = re.match(r"\d+", cpu_key(name) or "")
    return digits.group()[1] if cpu_vendor(name) == "intel" and digits and len(digits.group()) == 4 else None


def reference_keys(plan: dict) -> set[str]:
    return {cpu_key(m) for m in plan["hosts"].get("H100-A", {}).get("cpu_models", [])} - {None}


def cpu_rank(plan: dict, pod_type: str, cpu_name: str | None) -> int | None:
    """Preference of a CPU for a pod type (lower first), or None when the pod type does not take it."""
    host = plan["hosts"].get(pod_type, {})
    key, reference = cpu_key(cpu_name), reference_keys(plan)
    if host.get("cpu_models"):
        return 0 if key in {cpu_key(m) for m in host["cpu_models"]} else None
    if pod_type != "H100-B":
        return 0
    # A name with no model number is taken only from AMD, which cannot be H100-A's Intel CPU. An Intel name
    # without one (a VM's "Intel Xeon Processor (Sapphire Rapids)") could hide it.
    if key in reference or (key is None and cpu_vendor(cpu_name) != "amd"):
        return None
    if cpu_vendor(cpu_name) == "amd":
        return 0
    generations = {xeon_generation(m) for m in plan["hosts"]["H100-A"]["cpu_models"]}
    if cpu_vendor(cpu_name) == "intel" and xeon_generation(cpu_name) not in generations | {None}:
        return 1
    return 2


def host_problems(plan: dict, pod_type: str, facts: dict, cpu_rule: str) -> list[str]:
    """Why this host is wrong for the pod type: CPU model, GPU count and names, driver CUDA version."""
    device = plan["devices"][plan["pod_types"][pod_type]["device"]]
    floor = plan["hosts"]["filters"]["min_cuda"]
    problems = []
    names = facts.get("gpu_names") or []
    if len(names) != device["gpus"]:
        problems.append(f"{len(names)} GPUs, the plan needs {device['gpus']}")
    if any(name != device["expected_name"] for name in names):
        problems.append(f"GPUs {sorted(set(names))}, the plan needs {device['expected_name']!r}")
    cuda = facts.get("driver_cuda")
    if cuda is None or tuple(int(p) for p in str(cuda).split(".")[:2]) < tuple(int(p) for p in str(floor).split(".")[:2]):
        problems.append(f"the driver supports CUDA {cuda}, the plan needs {floor}")
    if cpu_rule == "strict" and cpu_rank(plan, pod_type, facts.get("cpu_model")) is None:
        problems.append(f"CPU {facts.get('cpu_model')!r} is not one the {pod_type} pod type takes")
    return problems


def read_host() -> dict:
    """The pod's CPU model, GPU names, driver version and the CUDA version the driver supports."""
    facts = {"cpu_model": None, "gpu_names": [], "driver": None, "driver_cuda": None}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                facts["cpu_model"] = value.strip()
                break
    except OSError:
        pass
    listed = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True, timeout=120).stdout
    rows = [[part.strip() for part in line.split(",")] for line in listed.strip().splitlines() if line.strip()]
    facts["gpu_names"] = [row[0] for row in rows]
    facts["driver"] = rows[0][1] if rows and len(rows[0]) > 1 else None
    header = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=120).stdout
    found = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", header)
    facts["driver_cuda"] = found.group(1) if found else None
    return facts


# --------------------------------------------------------------------------- candidates


def vast_offers(api, plan: dict, pod_type: str, disk_gb: int, excluded: set,
                cpu_rule: str = "strict") -> list[dict] | None:
    """Vast.ai offers that pass the filters, best first. None when Vast.ai could not be asked.

    Under H100-A's fallbacks (``cpu_rule`` loop or any) a CPU the pod type does not take is
    still offered, after every CPU it takes. The pod checks the CPU loop under ``loop``.
    """
    filters = plan["hosts"]["filters"]
    device = plan["devices"][plan["pod_types"][pod_type]["device"]]
    gpu = VAST_GPU[plan["pod_types"][pod_type]["device"]]
    query = {"gpu_name": {"eq": gpu}, "num_gpus": {"eq": device["gpus"]}, "rentable": {"eq": True},
             "rented": {"eq": False}, "cuda_max_good": {"gte": filters["min_cuda"]},
             "inet_down": {"gte": filters.get("min_download_mbps", 0)}, "type": "on-demand", "allocated_storage": disk_gb,
             "limit": 200}
    status, answer = pods.ask(api, "POST", "/api/v0/bundles/", query)
    if status != 200 or not isinstance(answer, dict):
        return None
    machines = plan["hosts"].get(pod_type, {}).get("machines", [])
    ranked = []
    for found in answer.get("offers") or []:
        if (found.get("gpu_name") != gpu or found.get("num_gpus") != device["gpus"]
                or float(found.get("cuda_max_good") or 0) < filters["min_cuda"]
                or float(found.get("inet_down") or 0) < filters.get("min_download_mbps", 0)
                or ("vast", found.get("machine_id")) in excluded):
            continue
        rank = cpu_rank(plan, pod_type, found.get("cpu_name"))
        if rank is None:
            if cpu_rule == "strict":
                continue
            rank = 3
        listed = machines.index(found["machine_id"]) if found.get("machine_id") in machines else len(machines)
        ranked.append(((listed, rank, float(found.get("dph_total") or 1e9)), found))
    return [{"provider": "vast", "place": found.get("machine_id"), "offer": found,
             "rate": float(found["dph_total"]), "cpu": found.get("cpu_name")}
            for _key, found in sorted(ranked, key=lambda item: item[0])]


def runpod_candidate(api, plan: dict, pod_type: str, excluded: set) -> dict | None:
    """Secure Cloud stock for the pod type's GPUs in the data centers not excluded, or None."""
    device = plan["devices"][plan["pod_types"][pod_type]["device"]]
    found = pods.stock(api, device["expected_name"], device["gpus"])
    if not found.get("known"):
        return None
    centers = sorted(c for c in found["data_centers"] if ("runpod", c) not in excluded)
    if not centers or device["gpus"] > found["max_count"]:
        return None
    return {"provider": "runpod", "place": None, "centers": centers, "stock": found, "cpu": None,
            "rate": found["per_gpu_hour"] * device["gpus"]}


def candidates(apis: dict, plan: dict, pod_type: str, disk_gb: int, excluded: set,
               cpu_rule: str = "strict") -> list[dict]:
    """Every acceptable host for the pod type, from its first provider that has any."""
    for provider in PROVIDERS[pod_type]:
        api = apis.get(provider)
        if api is None:
            continue
        if provider == "vast":
            machines = VAST_MACHINES[pod_type]
            found = [c for c in vast_offers(api, plan, pod_type, disk_gb, excluded, cpu_rule) or []
                     if c["place"] in machines]
            found.sort(key=lambda c: machines.index(c["place"]))
        else:
            one = runpod_candidate(api, plan, pod_type, excluded)
            found = [one] if one else []
        if found:
            return found
    return []


# --------------------------------------------------------------------------- jobs


def stage_configs(plan: dict, pod_type: str, stage: str, version: str = "", only: tuple = ()) -> list[str]:
    """The configuration ids a pod of this stage measures, in plan order."""
    chosen = [c for c in plan["configs"] if c["pod_type"] == pod_type]
    if stage == "pilot":
        chosen = [c for c in chosen if c["workload"] == "llama31_8b" and c["tp"] in (1, 8)]
    if version:
        chosen = [c for c in chosen if c["version"] == version]
    if only:
        chosen = [c for c in chosen if c["id"] in only]
    return [c["id"] for c in chosen]


def plan_jobs(plan: dict, stage: str, pod_types: list[str], runs: list[int], stamp: str, version: str = "",
              only: tuple = ()) -> list[dict]:
    """One job per (pod type, run), in the plan's declared order."""
    ordered = sorted(pod_types or plan["pod_types"], key=lambda p: plan["pod_types"][p]["order"])
    jobs = []
    for pod_type in ordered:
        configs = stage_configs(plan, pod_type, stage, version, only)
        if not configs:
            continue
        for run in runs or range(1, (1 if stage != "run" else plan["repeats"]) + 1):
            name = "-".join(p for p in ("" if stage == "run" else stage, pod_type.lower(), stamp, f"run{run}") if p)
            jobs.append({"pod_type": pod_type, "run": run, "name": name, "configs": configs,
                         # The pod measures its type's whole plan unless it is given a list, so a pilot needs one.
                         "all_configs": len(configs) == len(stage_configs(plan, pod_type, "run"))})
    return jobs


def pod_files(plan_name: str) -> dict[str, bytes]:
    """The files every pod gets, under REMOTE. They are read once, so a later edit reaches no later pod."""
    paths = {name: SCRIPTS / name for name in ("runpod_tp_decode.py", "vast_tp_decode.py", "measure_tp_decode.py",
                                               "tp_collectives.py", "tp_profile.py", "gpu_energy_protocol.py")}
    for name in ("launch.py", "measure.py", "l1_checks.py", "profile_summary.py", "sampler.py", "bandwidth.py",
                 "probe/pyproject.toml",
                 "probe/tp_decode_probe/__init__.py", "probe/tp_decode_probe/control.py",
                 "probe/tp_decode_probe/runtime.py"):
        paths[f"tp_followup/{name}"] = HERE / name
    for name in (plan_name, "requirements-v064.txt", "requirements-v035.txt"):
        paths[f"data/{name}"] = DATA / name
    return {name: path.read_bytes() for name, path in paths.items()}


# --------------------------------------------------------------------------- ledger


def read_ledger(data: Path) -> list[dict]:
    path = data / LEDGER
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _hours(entry: dict, now: datetime) -> float:
    start = datetime.fromisoformat(entry["created_utc"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(entry["deleted_utc"].replace("Z", "+00:00")) if entry.get("deleted_utc") else now
    return max(0.0, (end - start).total_seconds() / 3600)


def spent(data: Path, now: datetime | None = None) -> tuple[float, float]:
    """(total, the part of it estimated from quoted rates) over every pod in the ledger."""
    now = now or datetime.now(timezone.utc)
    billed = json.loads((data / BILLED).read_text()) if (data / BILLED).exists() else {}
    total = estimated = 0.0
    for entry in read_ledger(data):
        if not entry.get("created_utc"):
            continue
        known = (billed.get(f"{entry['provider']}:{entry['id']}") or {}).get("usd")
        if known is None:
            known = (entry.get("rate_usd_per_hour") or 0.0) * _hours(entry, now) + (entry.get("transfer_usd") or 0.0)
            estimated += known
        total += known
    return total, estimated


def runpod_billed(api, entry: dict) -> dict:
    """What RunPod billed for one pod, from /billing/pods over the pod's life plus an hour on each side."""
    start = datetime.fromisoformat(entry["created_utc"].replace("Z", "+00:00")) - timedelta(hours=1)
    end = datetime.fromisoformat((entry.get("deleted_utc") or _utc()).replace("Z", "+00:00")) + timedelta(hours=1)
    query = urllib.parse.urlencode({"podId": entry["id"], "bucketSize": "hour",
                                    "startTime": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                    "endTime": end.strftime("%Y-%m-%dT%H:%M:%SZ")})
    status, answer = pods.ask(api, "GET", f"/billing/pods?{query}")
    if status != 200 or not isinstance(answer, dict):
        return {"usd": None, "detail": f"RunPod answered {status}"}
    rows = [r for r in answer.get("records") or [] if r.get("podId") == entry["id"]]
    return {"usd": round(sum(float(r.get("totalAmount") or 0) for r in rows), 4) if rows else None,
            "rows": rows, "source": "GET /v2/billing/pods"}


def _mentions(row: dict, instance_id: str) -> bool:
    text = json.dumps({k: row.get(k) for k in ("source", "description", "metadata", "instance_id")})
    return re.search(rf"(?<!\d){re.escape(instance_id)}(?!\d)", text) is not None


def vast_billed(api, entry: dict) -> dict:
    """What Vast.ai charged for one instance, from /api/v0/charges/ over the days of its life."""
    start = datetime.fromisoformat(entry["created_utc"].replace("Z", "+00:00")) - timedelta(days=1)
    end = datetime.fromisoformat((entry.get("deleted_utc") or _utc()).replace("Z", "+00:00")) + timedelta(days=1)
    params = {"select_filters": {"day": {"gte": int(start.timestamp()), "lte": int(end.timestamp())},
                                 "type": {"in": ["instance"]}}, "limit": 100, "format": "table"}
    rows, token = [], None
    for _ in range(20):
        query = {**params, **({"after_token": token} if token else {})}
        encoded = "&".join(f"{k}={urllib.parse.quote_plus(v if isinstance(v, str) else json.dumps(v))}"
                           for k, v in query.items())
        status, answer = pods.ask(api, "GET", f"/api/v0/charges/?{encoded}")
        if status != 200 or not isinstance(answer, dict):
            return {"usd": None, "detail": f"Vast.ai answered {status}"}
        rows += answer.get("results") or []
        token = answer.get("next_token")
        if not token:
            break
    mine = [r for r in rows if _mentions(r, str(entry["id"]))]
    return {"usd": round(sum(float(r.get("amount") or 0) for r in mine), 4) if mine else None, "rows": mine,
            "source": "GET /api/v0/charges/"}


# --------------------------------------------------------------------------- copy-back


def manifest_problems(files: dict[str, bytes]) -> list[str]:
    """How the copied run files differ from the manifest's hashes of their recorded prefixes."""
    if "manifest.json" not in files:
        return ["no manifest.json"]
    try:
        manifest = json.loads(files["manifest.json"])
    except ValueError:
        return ["manifest.json is not JSON"]
    problems = []
    for name, digest in (manifest.get("files_sha256") or {}).items():
        if digest is None:
            continue
        size, data = (manifest.get("files_bytes") or {}).get(name), files.get(name)
        if data is None or size is None or len(data) < size:
            problems.append(f"{name} is missing or shorter than the manifest says")
        elif hashlib.sha256(data[:size]).hexdigest() != digest:
            problems.append(f"{name} does not match the manifest")
    return problems


def fetch_run(target: dict, name: str, run_dir: Path | None, raw_dir: Path, minutes: float, trace_minutes: float,
              required: bool = True) -> dict:
    """Copy the run's summary files (checked against the manifest), then the logs, then the raw traces.

    The summaries are tried until ``minutes`` pass, and a failure raises PodError when
    ``required``. A failed trace copy is only recorded.
    """
    fetched = {"run_files": [], "problems": [], "traces": None}
    deadline, source = monotonic() + minutes * 60, shlex.quote(f"{WORK}/results/{name}")
    files = None
    while True:
        result = pods.ssh(target, f"tar -C {source} -cf - .", timeout=max(30.0, deadline - monotonic()))
        problem = scrub(result.stderr.decode("utf-8", "replace")[-300:] or f"ssh exit code {result.returncode}")
        got = None
        if result.returncode == 0:
            try:
                got = pods._run_files(result.stdout)
                problems = manifest_problems(got)
            except (tarfile.TarError, ValueError) as exc:
                problems = [repr(exc)]
            if not problems:
                files = got
                break
            problem = "; ".join(problems)
        if not required or monotonic() + 20 >= deadline:
            if required:
                raise PodError(f"could not copy the run's files from the pod: {problem}")
            fetched["problems"].append(f"run files: {problem}")
            files = got  # whatever there was, for the reason
            break
        say(f"  {name}: copying the run's files failed ({problem.strip()[-120:]}). Trying again.")
        sleep(20)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if files is not None and run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        for file_name, data in files.items():
            (run_dir / file_name).write_bytes(data)
        fetched["run_files"] = sorted(files)
    for remote, local in ((f"{WORK}/{name}.log", "launcher.log"), (f"{WORK}/guard.log", "guard.log"),
                          (f"{WORK}/results/{name}.pod-side.json", "pod-side.json")):
        result = pods.ssh(target, f"cat {shlex.quote(remote)}", timeout=120)
        if result.returncode == 0:
            (raw_dir / local).write_text(scrub(result.stdout.decode("utf-8", "replace")))
        else:
            fetched["problems"].append(f"{local} was not copied")
    traces, deadline = raw_dir / "traces.tar", monotonic() + trace_minutes * 60
    command = f"tar -C {shlex.quote(WORK + '/traces')} -cf - {shlex.quote(name)}"
    for attempt in range(2):
        with open(traces, "wb") as handle:
            result = pods.ssh(target, command, timeout=max(60.0, deadline - monotonic()), stdout=handle)
        if result.returncode == 0 or attempt or monotonic() + 30 >= deadline:
            break
    if result.returncode:
        traces.unlink(missing_ok=True)
        fetched["traces"] = "not copied: " + scrub(result.stderr.decode("utf-8", "replace")[-200:] or "no traces")
    else:
        fetched["traces"] = f"{traces.name}, {traces.stat().st_size} bytes"
    return fetched


# --------------------------------------------------------------------------- one pod


class Launch:
    """What every pod of one launch shares: the APIs, the command line, the plan and the files."""

    def __init__(self, args, apis: dict, plan_name: str, plan: dict, data: Path, files: dict[str, bytes],
                 public_key: str = ""):
        self.args, self.apis, self.plan_name, self.plan, self.data = args, apis, plan_name, plan, data
        self.files, self.public_key = files, public_key
        self.runs_root = data / STAGES[args.stage][1]

    def minutes(self, pod_type: str) -> float:
        return self.args.max_minutes or MAX_MINUTES[pod_type]

    def limit(self, pod_type: str) -> float:
        """A pod's whole time: boot, run, copy-back of summaries and traces."""
        return self.args.boot_minutes + self.minutes(pod_type) + self.args.fetch_minutes + self.args.trace_minutes


def balance(provider: str, api) -> float | None:
    if provider == "vast":
        return vast.credit(api)
    status, answer = pods.ask(api, "GET", "/billing/balance")
    return float(answer["balanceAmount"]) if status == 200 and isinstance(answer, dict) and "balanceAmount" in answer \
        else None


def cost_bound(candidate: dict, minutes: float) -> float:
    if candidate["provider"] == "vast":
        return vast.instance_cost(candidate["offer"], minutes)
    return candidate["rate"] * minutes / 60


def funds_problem(launch: Launch, candidate: dict, pod_type: str) -> str:
    """Why this pod must not be created: the stop, or a balance that does not cover the pod's whole time."""
    bound = cost_bound(candidate, launch.limit(pod_type))
    total, estimated = spent(launch.data)
    if total + bound > launch.args.stop_usd:
        return (f"the spend so far (${total:.2f}, ${estimated:.2f} of it estimated) plus this pod's bound "
                f"(${bound:.2f}) passes the stop of ${launch.args.stop_usd:.2f}")
    api = launch.apis[candidate["provider"]]
    if candidate["provider"] == "vast":
        return vast.funds_problem(api, candidate["offer"], launch.limit(pod_type))
    device = launch.plan["devices"][launch.plan["pod_types"][pod_type]["device"]]
    return pods.funds_problem(api, candidate["stock"], device["gpus"], launch.limit(pod_type))


def create_request(launch: Launch, candidate: dict, label: str, pod_type: str) -> dict:
    if candidate["provider"] == "vast":
        return {"client_id": "me", "image": pods.IMAGE, "disk": launch.args.disk_gb, "label": PREFIX + label,
                "runtype": vast.RUNTYPE, "env": {}}
    device = launch.plan["devices"][launch.plan["pod_types"][pod_type]["device"]]
    floor = launch.plan["hosts"]["filters"]["min_cuda"]
    return {"name": PREFIX + label, "image": pods.IMAGE, "cloud": "SECURE",
            "gpu": {"id": device["expected_name"], "count": device["gpus"], "minCudaVersion": f"{floor:.1f}"},
            "disk": launch.args.disk_gb, "ports": ["22/tcp"], "startSsh": True,
            "dataCenterIds": candidate["centers"]}


def start_command(launch: Launch, job: dict, provider: str, guard_minutes: float, idle_minutes: float) -> str:
    """The shell line that starts the pod-side run detached from SSH and prints STARTED once it runs."""
    name = job["name"]
    argv = ["python3", f"{REMOTE}/tp_followup/launch.py", "pod-run", "--pod-type", job["pod_type"], "--run",
            str(job["run"]), "--plan-name", launch.plan_name, "--run-name", name, "--guard-minutes",
            f"{guard_minutes:g}", "--idle-minutes", f"{idle_minutes:g}", "--cpu-rule", launch.args.cpu_rule]
    if launch.args.stage == "l1":
        argv.append("--l1-checks")
    if not job["all_configs"]:
        argv += [item for cid in job["configs"] for item in ("--config", cid)]
    work, log, pid = (shlex.quote(p) for p in (WORK, f"{WORK}/{name}.log", f"{WORK}/{name}.pid"))
    path = f"export PATH={vast.EXTRA_PATH}:\"$PATH\"; " if provider == "vast" else ""
    return (f"{path}mkdir -p {work} || exit 1; rm -f {pid}; "
            f"nohup {shlex.join(argv)} > {log} 2>&1 < /dev/null & "
            f"for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do test -s {pid} && break; sleep 1; done; "
            f"{pods._alive(pid)} && echo {pods.STARTED}")


def _delete(provider: str, api, pod_id) -> bool:
    return vast.destroy(api, pod_id) if provider == "vast" else pods.delete_pod(api, pod_id)


def _named(provider: str, api, label: str) -> list | None:
    return vast.instances_labelled(api, label) if provider == "vast" else pods.pods_named(api, label)


def outcome_of(code: int | None) -> str:
    return {0: "finished", WRONG_HOST: "wrong host", SLOW_SETUP: "slow setup"}.get(code, "failed")


def run_pod(launch: Launch, job: dict, candidate: dict, index: int, state: dict) -> dict:
    """One pod from creation to deletion. Returns its record, which is also written under raw/.

    ``outcome`` is "finished", "wrong host", "slow setup", "not created", "no ssh",
    "left for collect" or "failed". Only "failed" counts as an attempt.
    """
    args, pod_type, provider = launch.args, job["pod_type"], candidate["provider"]
    api = launch.apis[provider]
    label = f"{job['name']}-p{index}"
    raw_dir = launch.data / "raw" / job["name"] / f"p{index}"
    request = create_request(launch, candidate, label, pod_type)
    record = {"job": job["name"], "pod": label, "stage": args.stage, "pod_type": pod_type, "run": job["run"],
              "provider": provider, "id": None, "place": candidate.get("place"), "request": request,
              "quoted_rate_usd_per_hour": candidate["rate"], "cpu_listed": candidate.get("cpu"),
              "files_sha256": {n: hashlib.sha256(d).hexdigest() for n, d in launch.files.items()},
              "balance_before": balance(provider, api), "create_sent_utc": _utc(), "exit_code": None,
              "outcome": "not created"}
    if provider == "vast":
        record["offer"] = {k: candidate["offer"].get(k) for k in vast.OFFER_FIELDS}
    state.update({"record": record, "raw_dir": raw_dir, "api": api, "provider": provider, "label": label,
                  "pod_id": None, "answer": "none", "keep": False, "cleaned": False, "data": launch.data})
    try:
        try:
            pod_id = (vast.create(api, candidate["offer"]["id"], request) if provider == "vast"
                      else pods.create_pod(api, request)["id"])
        except PodError as exc:
            state["answer"] = "refused" if exc.refused else "none"
            raise
        state.update({"pod_id": pod_id, "answer": "created"})
        record.update({"id": pod_id, "created_utc": _utc(), "outcome": "no ssh"})
        say(f"{label}: {provider} pod {pod_id} created")
        if provider == "vast":
            target, row = vast.wait_for_ssh(api, pod_id, args.ssh_key, launch.public_key, args.boot_minutes)
            record["host"] = {k: row.get(k) for k in INSTANCE_FIELDS}
            if row.get("machine_id") != candidate["place"]:
                raise PodError(f"the instance is on machine {row.get('machine_id')}, not {candidate['place']}")
        else:
            target, pod = pods.wait_for_ssh(api, pod_id, args.ssh_key, args.boot_minutes)
            record["host"] = {k: pod.get(k) for k in POD_FIELDS if k in pod}
            record["place"] = pod.get("dataCenterId")
        record.update({"ssh_ready_utc": _utc(), "outcome": "failed"})
        pods.upload(target, launch.files, REMOTE)
        guard = launch.minutes(pod_type) + args.fetch_minutes + args.trace_minutes + pods.GUARD_MARGIN_MINUTES
        idle = args.fetch_minutes + args.trace_minutes + pods.IDLE_MARGIN_MINUTES
        if provider == "vast":  # Vast.ai's guard is started from here, as vast_tp_decode.py does
            vast.start_guard(target, job["name"], guard, idle)
            guard = 0
        result = pods.ssh(target, start_command(launch, job, provider, guard, idle), timeout=90)
        if result.returncode or pods.STARTED.encode() not in result.stdout:
            record["fetched"] = fetch_run(target, job["name"], raw_dir / "partial", raw_dir, 2, 2, required=False)
            raise PodError("could not start the run on the pod: "
                           + scrub(result.stderr.decode("utf-8", "replace")[-300:] or "it ended at once"))
        record["started_utc"] = _utc()
        waiter = vast.wait_done if provider == "vast" else pods.wait_done
        code, why = waiter(api, pod_id, target, job["name"], launch.minutes(pod_type))
        record.update({"finished_utc": _utc(), "exit_code": code, "outcome": outcome_of(code)})
        if code == 0:
            state["keep"] = True  # until the summaries are here, the pod has their only copy
            record["fetched"] = fetch_run(target, job["name"], launch.runs_root / job["name"], raw_dir,
                                          args.fetch_minutes, args.trace_minutes)
            state["keep"] = False
            if args.stage in ("l1", "pilot"):  # the guard's delete, asked for now, as the first test's rehearsal did
                record["self_delete"] = (vast if provider == "vast" else pods).rehearse_self_delete(api, pod_id,
                                                                                                    target)
        else:
            record["error"] = why or f"the pod-side run exited with {code} ({record['outcome']})"
            say(f"{label}: {record['error']}")
            record["fetched"] = fetch_run(target, job["name"], raw_dir / "partial", raw_dir,
                                          min(args.fetch_minutes, 3), 3, required=False)
        side = raw_dir / "pod-side.json"
        try:
            record["pod_side"] = json.loads(side.read_text()) if side.exists() else None
        except ValueError:
            record["pod_side"] = "pod-side.json is not JSON"
    except PodError as exc:
        record["error"] = scrub(str(exc))
        say(f"{label}: {record['error']}")
    except Exception as exc:  # a bug or a local disk error: a pod with the only copy of a finished run is kept
        record["error"] = scrub(repr(exc))
        say(f"{label}: {record['error']}")
        raise
    except BaseException:  # Ctrl-C, SIGTERM, a closed terminal: the pod goes, whatever it was doing
        state["keep"] = False
        raise
    finally:
        clean_up(state)
    return record


def clean_up(state: dict) -> None:
    """Delete the pod (or find it by name when the create had no answer), then write its record and ledger line."""
    if not state or state["cleaned"]:
        return
    with pods.held_signals():
        record, provider, api = state["record"], state["provider"], state["api"]
        pod_id, label = state["pod_id"], PREFIX + state["label"]
        if pod_id is not None and state["keep"]:
            record.update({"deleted": False, "outcome": "left for collect"})
            say(f"POD {pod_id} ({provider}) WAS LEFT RUNNING. Its run finished and its summaries could not be "
                f"copied. Run `python {Path(__file__).name} collect {provider} {pod_id} {record['job']} --stage "
                f"{record['stage']}` once the connection is back. The pod deletes itself later on its own.")
        elif pod_id is not None:
            record["deleted"] = _delete(provider, api, pod_id)
        elif state["answer"] == "none":
            orphans = _named(provider, api, label)
            record["found_by_name"] = orphans
            record["deleted"] = bool(orphans) and all([_delete(provider, api, o) for o in orphans])
            if orphans:  # billed from at most the time the create was sent, so the ledger counts it
                record.update(id=orphans[0], created_utc=record["create_sent_utc"])
        else:
            record["deleted"] = True
        record["deleted_utc"] = _utc() if record["deleted"] else None
        try:
            record["balance_after"] = balance(provider, api)
        except Exception as exc:  # the record and ledger line must still be written
            record["balance_after"] = None
            say(f"{record['pod']}: the balance could not be read after the delete ({exc!r})")
        entry = {k: record.get(k) for k in ("job", "pod", "stage", "pod_type", "run", "provider", "id", "place",
                                            "created_utc", "deleted_utc", "deleted", "outcome", "exit_code",
                                            "balance_before", "balance_after")}
        host = record.get("host") or {}
        entry["rate_usd_per_hour"] = (host.get("dph_total") or host.get("costPerHr") or host.get("cost")
                                      or record["quoted_rate_usd_per_hour"])
        # Vast.ai bills downloads apart from the hourly rate. Estimated as the pre-create bound does.
        entry["transfer_usd"] = (float((record.get("offer") or {}).get("inet_down_cost") or 0) * vast.TRANSFER_GB
                                 if provider == "vast" else 0.0)
        try:
            state["raw_dir"].mkdir(parents=True, exist_ok=True)
            (state["raw_dir"] / "pod.json").write_text(scrub(json.dumps(record, indent=1)) + "\n")
            if record.get("created_utc"):
                with open(state["data"] / LEDGER, "a") as handle:
                    handle.write(scrub(json.dumps(entry, sort_keys=True)) + "\n")
        except (OSError, ValueError) as exc:
            say(f"{record['pod']}: the record was not written ({exc!r})")
        if not record["deleted"] and record["outcome"] != "left for collect" and record.get("found_by_name") != []:
            say(f"A POD NAMED {label} MAY STILL BE RUNNING ({pod_id or 'id unknown'}). Run `python "
                f"{Path(__file__).name} sweep --delete`.")
        state["cleaned"] = True


def run_job(launch: Launch, job: dict) -> str:
    """Pods for one job until its run finishes. Returns "finished", "no host", "failed" or "stopped"."""
    excluded: set = set()
    attempts = host_tries = 0
    index = 0
    waiting_since = None  # wall-clock time, so a Mac asleep does not stretch the wait

    def wait(why: str) -> bool:
        """Sleep until the next stock check. False once the job has waited ``--wait-minutes``."""
        nonlocal waiting_since
        now = wall_clock()
        waiting_since = now if waiting_since is None else waiting_since
        left = launch.args.wait_minutes * 60 - (now - waiting_since)
        if left <= 0:
            say(f"{job['name']}: {why} after {launch.args.wait_minutes:g} minutes of waiting")
            return False
        say(f"{job['name']}: {why}. Checking again in {min(launch.args.poll_minutes, left / 60):.0f} minutes.")
        sleep(min(launch.args.poll_minutes * 60, left))
        return True

    while attempts < launch.args.attempts and host_tries < launch.args.host_tries:
        found = candidates(launch.apis, launch.plan, job["pod_type"], launch.args.disk_gb, excluded,
                           launch.args.cpu_rule)
        if not found:
            if not wait(f"no host passes the filters for {job['pod_type']}"):
                return "no host"
            continue
        candidate = found[0]
        short = funds_problem(launch, candidate, job["pod_type"])
        if short:
            say(f"{job['name']}: {short}")
            return "stopped"
        index += 1
        state: dict = {}
        try:
            record = run_pod(launch, job, candidate, index, state)
        except BaseException:
            clean_up(state)
            raise
        outcome, place = record["outcome"], (candidate["provider"], record.get("place"))
        if outcome == "not created" and NO_CAPACITY.search(record.get("error") or ""):
            # The list showed stock, and the provider had none left for the create.
            if not wait(f"{candidate['provider']} had no {job['pod_type']} pod for the create"):
                return "no host"
            continue
        waiting_since = None
        if outcome == "finished":
            traces = (record.get("fetched") or {}).get("traces")
            say(f"{job['name']}: finished. Traces: {traces}.")
            return "finished"
        if outcome == "left for collect":
            return "stopped"
        if outcome == "failed":
            attempts += 1
            say(f"{job['name']}: attempt {attempts} of {launch.args.attempts} failed")
            continue
        host_tries += 1  # not an attempt: the host was wrong, slow, or never came up
        # A data center's hosts mostly share a CPU model, so the next pod goes to another one.
        excluded.add(place)
        say(f"{job['name']}: {outcome}, not an attempt ({host_tries} of {launch.args.host_tries} host tries)")
    return "failed"


# --------------------------------------------------------------------------- local commands


def _positive(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"{text} is not a number above 0")
    return value


def _minutes(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"{text} is not a number of minutes")
    return value


def _apis(providers: set, need: bool) -> dict:
    apis = {}
    for provider in providers:
        try:
            apis[provider] = vast.Api(vast.api_key()) if provider == "vast" else pods.Api(pods.api_key())
        except SystemExit as exc:
            if need:
                raise
            say(f"{provider}: not checked ({exc})")
    return apis


def select(args) -> tuple[str, dict, list[dict]]:
    plan_name = STAGES[args.stage][0]
    plan = json.loads((args.data / plan_name).read_text())
    pod_types = [p for p in args.pod_types.split(",") if p]
    unknown = sorted(set(pod_types) - set(plan["pod_types"]))
    if unknown:
        raise SystemExit(f"not in {plan_name}: {', '.join(unknown)}")
    runs = [int(r) for r in args.runs.split(",") if r]
    only = tuple(c for c in args.configs.split(",") if c)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jobs = plan_jobs(plan, args.stage, pod_types, runs, stamp, args.version, only)
    if not jobs:
        raise SystemExit("nothing to run")
    return plan_name, plan, jobs


def cmd_plan(args) -> int:
    plan_name, plan, jobs = select(args)
    print(f"{plan_name}: {len(jobs)} job(s), one pod at a time, into {STAGES[args.stage][1]}/")
    for job in jobs:
        print(f"  {job['name']}: {job['pod_type']} run {job['run']}, {len(job['configs'])} configurations")
    apis = _apis({p for job in jobs for p in PROVIDERS[job["pod_type"]]}, need=False)
    for pod_type in dict.fromkeys(job["pod_type"] for job in jobs):
        found = candidates(apis, plan, pod_type, args.disk_gb, set())
        limit = args.boot_minutes + (args.max_minutes or MAX_MINUTES[pod_type]) + args.fetch_minutes + \
            args.trace_minutes
        if not found:
            print(f"{pod_type}: no host passes the filters right now")
            continue
        for c in found[:3]:
            where = f"machine {c['place']}" if c["provider"] == "vast" else f"data centers {', '.join(c['centers'])}"
            print(f"{pod_type}: {c['provider']} {where}, CPU {c.get('cpu') or 'checked on the pod'}, "
                  f"${c['rate']:.2f} per hour, bound ${cost_bound(c, limit):.2f} for {limit:g} minutes")
    total, estimated = spent(args.data)
    print(f"Spend in the ledger: ${total:.2f} (${estimated:.2f} of it estimated from quoted rates)")
    for provider, api in apis.items():
        have = balance(provider, api)
        print(f"{provider} balance: " + ("could not be read" if have is None else f"${have:.2f}"))
    return 0


def on_battery() -> bool:
    """True when this is a Mac running on its battery (L1 #2 was lost on 2026-12-12 when one slept at 1%)."""
    if sys.platform != "darwin":
        return False
    try:
        result = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return "'Battery Power'" in result.stdout


def cmd_run(args) -> int:
    plan_name, plan, jobs = select(args)
    if not args.spend:
        print(f"{len(jobs)} job(s) would start pods. Nothing was created. Add --spend and --stop-usd.")
        return 0
    if args.stop_usd is None:
        raise SystemExit("--stop-usd is required with --spend")
    if args.cpu_rule != "strict" and {job["pod_type"] for job in jobs} != {"H100-A"}:
        raise SystemExit(f"--cpu-rule {args.cpu_rule} is H100-A's fallback (design section 9). Run H100-A alone "
                         "with it.")
    for job in jobs:
        if (args.data / STAGES[args.stage][1] / job["name"]).exists():
            raise SystemExit(f"{job['name']} already exists")
    if on_battery():
        raise SystemExit("this Mac is running on its battery. Plug it in first. At low battery a Mac sleeps whatever "
                         "caffeinate asks, and a sleeping launcher copies nothing before the pod deletes itself.")
    providers = {p for job in jobs for p in PROVIDERS[job["pod_type"]]}
    apis = _apis(providers, need=True)
    public_key = ""
    if "vast" in providers:
        try:
            public_key = Path(args.ssh_key + ".pub").expanduser().read_text().strip()
        except OSError as exc:
            raise SystemExit(f"the public key {args.ssh_key}.pub could not be read ({exc})") from exc
    launch = Launch(args, apis, plan_name, plan, args.data, pod_files(plan_name), public_key)
    pods.keep_awake()
    for number in pods.SIGNALS:  # a pod is still deleted after any of these
        if signal.getsignal(number) is not signal.SIG_IGN:
            signal.signal(number, pods._stop)
    for index, job in enumerate(jobs):
        result = run_job(launch, job)
        if result == "finished":
            continue
        say(f"{job['name']}: {result}. Stopping with {len(jobs) - index - 1} job(s) not started.")
        return 1
    return 0


def cmd_ledger(args) -> int:
    entries = read_ledger(args.data)
    apis = _apis({e["provider"] for e in entries}, need=False)
    billed = {}
    for entry in entries:
        if not entry.get("created_utc") or entry["provider"] not in apis:
            continue
        api = apis[entry["provider"]]
        billed[f"{entry['provider']}:{entry['id']}"] = (vast_billed(api, entry) if entry["provider"] == "vast"
                                                         else runpod_billed(api, entry))
    (args.data / BILLED).write_text(json.dumps(billed, indent=1, sort_keys=True) + "\n")
    total, estimated = spent(args.data)
    for entry in entries:
        usd = (billed.get(f"{entry['provider']}:{entry['id']}") or {}).get("usd")
        print(f"{entry['pod']} {entry['provider']} {entry['id']} {entry['outcome']}: "
              + ("not billed yet" if usd is None else f"${usd:.2f}"))
    print(f"Spend: ${total:.2f}, of which ${estimated:.2f} is estimated from quoted rates")
    return 0


def cmd_sweep(args) -> int:
    """List (and with --delete, delete) this launcher's pods. Exits 1 when a provider could not be checked."""
    apis, left, unchecked = _apis({"vast", "runpod"}, need=False), 0, 0
    for provider in ("vast", "runpod"):
        api = apis.get(provider)
        rows = None
        if api is not None and provider == "vast":
            rows = vast.list_instances(api)
            names = "label"
        elif api is not None:
            status, listing = pods.ask(api, "GET", "/pods")
            rows = listing.get("pods") if status == 200 and isinstance(listing, dict) else None
            names = "name"
        if not isinstance(rows, list):
            print(f"{provider}: the pod list could not be read, so its pods are NOT checked")
            unchecked += 1
            continue
        mine = [(r["id"], r.get(names)) for r in rows if str(r.get(names) or "").startswith(PREFIX)]
        if not mine:
            print(f"{provider}: no pod named {PREFIX}*")
        for pod_id, label in mine:
            print(f"{provider} {pod_id} {label}")
            if args.delete:
                gone = _delete(provider, api, pod_id)
                print("  deleted" if gone else "  NOT deleted")
                left += not gone
    return 1 if left or unchecked else 0


def _recorded(data: Path, job: str, provider: str, pod_id) -> dict | None:
    """The launcher's record of this pod, if it wrote one."""
    for path in sorted((data / "raw" / job).glob("p*/pod.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if record.get("provider") == provider and str(record.get("id")) == str(pod_id):
            return record
    return None


def update_ledger(data: Path, provider: str, pod_id, **changes) -> bool:
    """Change the ledger line of one pod in place. False when the ledger has none."""
    entries, hit = read_ledger(data), False
    for entry in entries:
        if entry.get("provider") == provider and str(entry.get("id")) == str(pod_id):
            entry.update(changes)
            hit = True
    if hit:
        (data / LEDGER).write_text("".join(scrub(json.dumps(e, sort_keys=True)) + "\n" for e in entries))
    return hit


def cmd_collect(args) -> int:
    """Copy a run from a pod left for collect, delete the pod and close its ledger line."""
    record = _recorded(args.data, args.job, args.provider, args.pod)
    stage = (record or {}).get("stage") or args.stage  # the stage the pod was launched for
    if stage != args.stage:
        print(f"{args.job} was launched for stage {stage}, so its files go to {STAGES[stage][1]}/")
    api = _apis({args.provider}, need=True)[args.provider]
    if args.provider == "vast":
        state, row = vast.instance(api, int(args.pod))
        target = vast.ssh_target(row, args.ssh_key) if state not in (None, vast.GONE) else None
        waiter, pod_id = vast.wait_done, int(args.pod)
    else:
        status, pod = pods.ask(api, "GET", f"/pods/{args.pod}")
        target = pods._target(pod, args.ssh_key) if status == 200 and isinstance(pod, dict) else None
        waiter, pod_id = pods.wait_done, args.pod
    if not target:
        raise SystemExit(f"{args.provider} pod {args.pod} has no SSH address")
    code, why = waiter(api, pod_id, target, args.job, 0)
    if code is None:
        print(f"{why}. The pod was left as it is.")
        return 1
    raw_dir = args.data / "raw" / args.job / "collect"
    # Only a finished run enters the stage's folder. A failed one is kept with the pod's records.
    run_dir = args.data / STAGES[stage][1] / args.job if code == 0 else raw_dir / "partial"
    try:
        fetched = fetch_run(target, args.job, run_dir, raw_dir, args.fetch_minutes, args.trace_minutes)
    except PodError as exc:
        print(f"{exc}. The pod was left as it is.")
        return 1
    print(f"{args.job}: exit code {code}, fetched {fetched}")
    deleted = _delete(args.provider, api, pod_id)
    print("pod deleted" if deleted else f"POD {args.pod} MAY STILL BE RUNNING")
    if not update_ledger(args.data, args.provider, pod_id, deleted=deleted, deleted_utc=_utc() if deleted else None,
                         outcome="finished" if code == 0 else outcome_of(code), exit_code=code):
        print(f"the ledger has no line for {args.provider} pod {args.pod}: add its spend by hand")
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "collect.json").write_text(json.dumps({"exit_code": code, "fetched": fetched, "deleted": deleted,
                                                      "collected_utc": _utc()}, indent=1) + "\n")
    return 0 if deleted else 1


def address_hits(data: Path) -> list[tuple[str, int, str]]:
    """(file, line, address) for every IPv4 or IPv6 address in the data folder outside raw/.

    Run files are checked by hash and never scrubbed, so they are searched before a commit.
    127.0.0.1 and the package versions pinned in the lock files match the pattern and are allowed,
    with the dotted part of a longer version such as 0.2.1.1.post7.
    """
    allowed = {"127.0.0.1"}
    for lock in sorted(data.glob("requirements-*.txt")):
        for version in re.findall(r"==([\w.+!-]+)", lock.read_text()):
            allowed.update([version, *IPV4.findall(version)])
    hits = []
    for path in sorted(p for p in data.rglob("*") if p.is_file()):
        name = path.relative_to(data)
        if name.parts[0] == "raw":
            continue
        with (gzip.open(path, "rt", errors="replace") if path.suffix == ".gz"
              else path.open(errors="replace")) as handle:
            for number, line in enumerate(handle, 1):
                hits += [(name.as_posix(), number, a) for a in IPV4.findall(line) + IPV6.findall(line)
                         if a not in allowed]
    return hits


def cmd_scan(args) -> int:
    hits = address_hits(args.data)
    for name, number, address in hits:
        print(f"{name}:{number}: {address}")
    print(f"{len(hits)} addresses found: keep those files out of the commit" if hits
          else "no addresses outside raw/")
    return 1 if hits else 0


# --------------------------------------------------------------------------- on the pod


def run_limited(argv: list[str], env: dict, deadline: float, capture: bool = False) -> str:
    """Run a setup command. SlowSetup when it passes the deadline, CalledProcessError when it fails."""
    print("+", shlex.join(argv), flush=True)
    left = deadline - monotonic()
    if left <= 0:
        raise SlowSetup(f"no time left for {argv[0]}")
    process = subprocess.Popen(argv, env=env, start_new_session=True, stdout=subprocess.PIPE if capture else None,
                               text=True)
    try:
        out, _ = process.communicate(timeout=left)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise SlowSetup(f"{shlex.join(argv)[:200]} ran past the {SETUP_LIMIT_MINUTES}-minute limit") from None
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, argv)
    return out or ""


def pinned_uv(work: Path, limit_s: float) -> str:
    """The pinned uv, installed with the image's uv, as runpod_tp_decode.py does, within the setup limit."""
    deadline, tools = monotonic() + limit_s, work / "uv"
    run_limited(["uv", "venv", str(tools)], dict(os.environ), deadline)
    run_limited(["uv", "pip", "install", "--python", str(tools / "bin" / "python"), pods.UV_PIN], dict(os.environ),
                deadline)
    return str(tools / "bin" / "uv")


def build_env(work: Path, uv: str, version: str, plan: dict, record: dict, limit_s: float) -> Path:
    """One version's environment from its lock, checked against it, then the probe without dependencies."""
    deadline = monotonic() + limit_s
    lock = Path(REMOTE) / "data" / plan["versions"][version]["lock"]
    python = work / f"venv-{version}" / "bin" / "python"
    env = {**os.environ, "UV_PYTHON_PREFERENCE": "only-managed"}
    began = monotonic()
    run_limited([uv, "venv", "--python", pods.PYTHON, str(python.parent.parent)], env, deadline)
    run_limited([uv, "pip", "sync", "--python", str(python), str(lock)], env, deadline)
    listed = run_limited([uv, "pip", "list", "--python", str(python), "--format", "json"], env, deadline, True)
    installed = {re.sub(r"[-_.]+", "-", p["name"]).lower(): p["version"] for p in json.loads(listed)}
    problems = pods.environment_problems(pods.read_requirements(lock), installed)
    if problems:
        raise SystemExit(f"the {version} environment differs from its lock: " + "; ".join(problems))
    run_limited([uv, "pip", "install", "--python", str(python), "--no-deps", "--no-build-isolation",
                 f"{REMOTE}/tp_followup/probe"], env, deadline)
    probe = run_limited([str(python), "-c", "import importlib.metadata as m; print(m.version('tp-decode-probe'))"],
                        env, deadline, True).strip()
    record.setdefault("environments", {})[version] = {
        "seconds": round(monotonic() - began, 1), "packages": len(installed), "probe": probe,
        "lock_sha256": pods._sha256(str(lock))}
    return python


def cpu_loop_seconds(python: Path, iterations: int) -> float:
    code = (f"import sys, json; sys.path.insert(0, {REMOTE!r}); import measure_tp_decode as m; "
            f"print(json.dumps(m.cpu_benchmark({iterations})))")
    out = subprocess.run([str(python), "-c", code], capture_output=True, text=True, timeout=600, check=True).stdout
    return json.loads(out)["seconds"]


def fetch_weights(work: Path, uv: str, plan_name: str, workloads: list[str], record: dict, limit_s: float) -> None:
    """Both models' pinned weights, with the first test's downloader and shard check, within one limit."""
    deadline, began = monotonic() + limit_s, monotonic()
    python = work / "fetch-venv" / "bin" / "python"
    env = {**os.environ, "UV_PYTHON_PREFERENCE": "only-managed"}
    run_limited([uv, "venv", "--python", pods.PYTHON, str(python.parent.parent)], env, deadline)
    run_limited([uv, "pip", "install", "--python", str(python), *pods.FETCH_PINS], env, deadline)
    for workload in workloads:
        run_limited([str(python), f"{REMOTE}/runpod_tp_decode.py", "pod-fetch", "--plan",
                     f"{REMOTE}/data/{plan_name}", "--workload", workload], pods.fetch_env(work), deadline)
    record["weights"] = {"seconds": round(monotonic() - began, 1), "workloads": workloads}


def pod_run(args, steps: dict | None = None) -> int:
    """On the pod: guard, host check, environments, weights, measurement, then an exit code and a record.

    ``steps`` replaces the slow parts in tests.
    """
    steps = {"read_host": read_host, "pinned_uv": pinned_uv, "build_env": build_env,
             "cpu_loop_seconds": cpu_loop_seconds, "fetch_weights": fetch_weights,
             "measure": lambda command, env: subprocess.run(command, env=env).returncode, **(steps or {})}
    work = Path(args.work or WORK)
    results = work / "results"
    results.mkdir(parents=True, exist_ok=True)
    try:
        os.setsid()  # its own session, so the end of the SSH session that started it cannot reach it
    except OSError:
        pass
    marker = results / f"{args.run_name}.exit_code"
    if args.guard_minutes > 0:  # RunPod: the guard starts here, as in runpod_tp_decode.py
        guard = pods.start_guard(work, args.guard_minutes, args.idle_minutes, marker)
        sleep(1)
        if guard.poll() is not None:
            raise SystemExit("the guard that deletes this pod did not start, see guard.log")
    (work / f"{args.run_name}.pid").write_text(f"{os.getpid()}\n")
    record = {"run": args.run_name, "started_utc": _utc(), "host": pods.host_facts(), "seconds": {},
              "cpu_rule": args.cpu_rule}
    step, limit_s = "host", args.setup_limit_minutes * 60
    try:
        plan = json.loads((Path(REMOTE) / "data" / args.plan_name).read_text())
        configs = [c for c in plan["configs"] if c["pod_type"] == args.pod_type
                   and (not args.config or c["id"] in args.config)]
        versions = [v for v in plan["pod_types"][args.pod_type]["versions"] if any(c["version"] == v for c in configs)]
        facts = steps["read_host"]()
        record["host_check"] = facts
        problems = host_problems(plan, args.pod_type, facts, args.cpu_rule)
        if problems:
            raise WrongHost("; ".join(problems))
        step = "environment"
        uv = steps["pinned_uv"](work, limit_s)
        pythons = {v: steps["build_env"](work, uv, v, plan, record, limit_s) for v in versions}
        if args.cpu_rule == "loop":
            reference = plan["hosts"]["H100-A"]["cpu_loop_reference_s"]
            seconds = steps["cpu_loop_seconds"](pythons[versions[0]], plan["cpu_benchmark"]["loop_iterations"])
            record["cpu_loop_s"] = seconds
            if abs(seconds / reference - 1) > 0.10:
                raise WrongHost(f"the CPU loop took {seconds:.3f} s, more than 10% from {reference} s")
        step = "weights"
        workloads = sorted({c["workload"] for c in configs})
        steps["fetch_weights"](work, uv, args.plan_name, workloads, record, limit_s)
        step = "measurement"
        command = [str(pythons.get("v064", pythons[versions[0]])), f"{REMOTE}/tp_followup/measure.py", "--plan",
                   f"{REMOTE}/data/{args.plan_name}", "--pod-type", args.pod_type, "--run", str(args.run), "--out",
                   str(results / args.run_name), "--trace-dir", str(work / "traces" / args.run_name)]
        if facts.get("cpu_model"):
            command += ["--expect-cpu", facts["cpu_model"]]
        command += [item for v in versions for item in ("--python", f"{v}={pythons[v]}")]
        command += [item for cid in args.config for item in ("--config", cid)]
        print("+", shlex.join(command), flush=True)
        began = monotonic()
        code = steps["measure"](command, pods.runner_env(work))
        record["seconds"][step] = round(monotonic() - began, 1)
        if args.l1_checks and code == 0:
            step, began = "l1 checks", monotonic()
            checks = [command[0], f"{REMOTE}/tp_followup/l1_checks.py", "--plan", f"{REMOTE}/data/{args.plan_name}",
                      "--out", str(results / args.run_name)]
            checks += [item for v in versions for item in ("--python", f"{v}={pythons[v]}")]
            print("+", shlex.join(checks), flush=True)
            if steps["measure"](checks, pods.runner_env(work)):
                raise RuntimeError("l1_checks.py did not finish, see the launcher log")
            record["seconds"][step] = round(monotonic() - began, 1)
    except WrongHost as exc:
        code, record["error"] = WRONG_HOST, f"wrong host: {exc}"
    except SlowSetup as exc:
        code, record["error"] = SLOW_SETUP, f"{step}: {exc}"
    except (Exception, SystemExit) as exc:  # whatever went wrong, the launcher must still get an exit code
        code = FAILED[step]
        record["error"] = f"{step}: {exc!r}"
    if "error" in record:
        print(record["error"], flush=True)
    record.update({"finished_utc": _utc(), "exit_code": code})
    (results / args.run_name).mkdir(parents=True, exist_ok=True)
    (results / f"{args.run_name}.pod-side.json").write_text(json.dumps(record, indent=1) + "\n")
    marker.write_text(f"{code}\n")  # written last: the launcher and the guard wait for it
    return code


# --------------------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub):
        sub.add_argument("--data", type=Path, default=DATA, help=argparse.SUPPRESS)
        sub.add_argument("--stage", choices=sorted(STAGES), default="run")
        sub.add_argument("--fetch-minutes", type=float, default=10, help="time to copy a run's summary files")
        sub.add_argument("--trace-minutes", type=float, default=80,
                         help="time to copy a run's raw traces. The pod also waits this long for a lost launcher")
        sub.add_argument("--ssh-key", default=str(Path("~/.ssh/id_ed25519").expanduser()))

    def chosen(sub):
        common(sub)
        sub.add_argument("--pod-types", default="", help="comma-separated pod types (default: all, in plan order)")
        sub.add_argument("--runs", default="", help="comma-separated run numbers (default: the plan's)")
        sub.add_argument("--version", default="", help="only this vLLM version's configurations")
        sub.add_argument("--configs", default="", help="only these configuration ids")
        sub.add_argument("--boot-minutes", type=float, default=30)
        sub.add_argument("--max-minutes", type=float, default=0, help="pod-side run limit (default: per pod type)")
        sub.add_argument("--disk-gb", type=int, default=300)

    chosen(commands.add_parser("plan", help="list the jobs, the hosts that pass the filters, and cost bounds"))
    run = commands.add_parser("run", help="create pods and measure (needs --spend and --stop-usd)")
    chosen(run)
    run.add_argument("--spend", action="store_true", help="really create pods, which costs money")
    run.add_argument("--stop-usd", type=float, default=None, help="refuse a pod that could take the spend past this")
    run.add_argument("--cpu-rule", choices=("strict", "loop", "any"), default="strict",
                     help="strict: the plan's CPU models. loop: H100-A's 24-hour fallback. any: its 72-hour one.")
    run.add_argument("--attempts", type=int, default=None,
                     help="pods per job whose run fails after it starts (default: 1 for l1 and pilot, where a "
                          "failure means a fix first, and 2 for run, as section 9 allows one repeat)")
    run.add_argument("--host-tries", type=int, default=4, help="pods per job that are wrong, slow or never up")
    run.add_argument("--wait-minutes", type=_minutes, default=1440,
                     help="how long a job waits for a host in stock before the launcher stops (wall clock)")
    run.add_argument("--poll-minutes", type=_positive, default=10, help="how often a waiting job checks the stock")
    common(commands.add_parser("ledger", help="add each provider's billed amount to the ledger and print the spend"))
    sweep = commands.add_parser("sweep", help=f"list pods named {PREFIX}* on both providers")
    common(sweep)
    sweep.add_argument("--delete", action="store_true")
    collect = commands.add_parser("collect", help="copy a finished run from a pod that is still up, then delete it")
    common(collect)
    collect.add_argument("provider", choices=("vast", "runpod"))
    collect.add_argument("pod")
    collect.add_argument("job")
    scan = commands.add_parser("scan", help="search the data folder outside raw/ for IP addresses before a commit")
    scan.add_argument("--data", type=Path, default=DATA, help=argparse.SUPPRESS)

    pod = commands.add_parser("pod-run")  # runs on the pod
    for name in ("pod-type", "plan-name", "run-name"):
        pod.add_argument(f"--{name}", required=True)
    pod.add_argument("--run", type=int, required=True)
    pod.add_argument("--guard-minutes", type=float, required=True)
    pod.add_argument("--idle-minutes", type=float, required=True)
    pod.add_argument("--cpu-rule", choices=("strict", "loop", "any"), default="strict")
    pod.add_argument("--config", action="append", default=[])
    pod.add_argument("--l1-checks", action="store_true")
    pod.add_argument("--setup-limit-minutes", type=float, default=SETUP_LIMIT_MINUTES)
    pod.add_argument("--work", default="", help=argparse.SUPPRESS)

    args = parser.parse_args(argv)
    if args.command == "run" and args.attempts is None:
        args.attempts = 2 if args.stage == "run" else 1
    handlers = {"plan": cmd_plan, "run": cmd_run, "ledger": cmd_ledger, "sweep": cmd_sweep, "collect": cmd_collect,
                "scan": cmd_scan, "pod-run": pod_run}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
