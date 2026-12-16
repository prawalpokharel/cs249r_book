"""Tests for the follow-up launcher (paper/scripts/tp_followup/launch.py).

No pod is created. The RunPod and Vast.ai APIs are a fake that answers the calls the
launcher and the first test's launchers make, and SSH is a fake that answers each
shell line the launcher sends.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import tarfile
import types
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLLOW = ROOT / "paper" / "scripts" / "tp_followup"
DATA = ROOT / "paper" / "data" / "gpu-tp-followup"
IP = "203.0.113.9"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def launch():
    return _load("tp_followup_launch", FOLLOW / "launch.py")


@pytest.fixture(scope="module")
def plan():
    return json.loads((DATA / "plan.json").read_text())


@pytest.fixture
def quiet(launch, monkeypatch):
    for module in (launch, launch.pods, launch.vast):
        monkeypatch.setattr(module, "sleep", lambda seconds: None)
    monkeypatch.setattr(launch.pods, "say", lambda *parts: None)
    monkeypatch.setattr(launch, "say", lambda *parts: None)


def offer(machine, cpu, price, cuda=13.2, inet=1200.0, gpus=8, gpu="H100 SXM"):
    return {"id": machine * 10, "machine_id": machine, "num_gpus": gpus, "gpu_name": gpu, "cuda_max_good": cuda,
            "inet_down": inet, "cpu_name": cpu, "dph_total": price, "inet_down_cost": 0.0}


class FakeCloud:
    """RunPod's and Vast.ai's REST answers for the calls the launchers make."""

    def __init__(self, offers=(), centers=None, credit=500.0, billing=(), charges=()):
        self.offers, self.credit, self.billing, self.charges = list(offers), credit, list(billing), list(charges)
        self.centers = {"US-MO-1": "HIGH", "EU-RO-1": "LOW"} if centers is None else centers
        self.calls, self.deleted, self.instances = [], set(), {}

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        if path == "/api/v0/bundles/":
            return 200, {"offers": self.offers}
        if path == "/api/v0/users/current":
            return 200, {"credit": self.credit}
        if path == "/billing/balance":
            return 200, {"balanceAmount": self.credit, "billingMode": "PREPAID"}
        if path.startswith("/catalog/gpus/"):
            return 200, {"price": {"secure": 2.19}, "maxCount": {"secure": 8}, "availability": "HIGH",
                         "dataCenters": [{"id": k, "availability": v} for k, v in self.centers.items()]}
        if path.startswith("/api/v0/asks/"):
            new = 700 + len(self.instances)
            self.instances[new] = int(path.split("/")[4]) // 10
            return 200, {"success": True, "new_contract": new}
        if path.startswith("/api/v0/instances/") and path.endswith("/ssh/"):
            return 200, {"success": True}
        if path.startswith("/api/v0/instances/"):
            pod = int(path.split("/")[4])
            if method == "DELETE":
                self.deleted.add(pod)
                return 200, {"success": True}
            if pod in self.deleted:
                return 404, None
            return 200, {"instances": {"id": pod, "machine_id": self.instances[pod], "actual_status": "running",
                                       "public_ipaddr": IP, "ports": {"22/tcp": [{"HostPort": "41234"}]},
                                       "dph_total": 27.4, "cpu_name": "Xeon® Platinum 8462Y+", "geolocation": "TW"}}
        if path.startswith("/billing/pods"):
            return 200, {"records": self.billing, "metadata": {}}
        if path == "/pods" and method == "POST":
            pod = f"rp{len(self.instances) + 1}"
            self.instances[pod] = body
            return 201, {"id": pod, "name": body["name"]}
        if path == "/pods":
            return 200, {"pods": [{"id": k, "name": v["name"]} for k, v in self.instances.items()
                                  if k not in self.deleted]}
        if path.startswith("/pods/"):
            pod = path.split("/")[2]
            if method == "DELETE":
                self.deleted.add(pod)
                return 200, {}
            if pod in self.deleted or pod not in self.instances:
                return 404, None
            return 200, {"id": pod, "status": "RUNNING", "dataCenterId": "US-MO-1", "cudaVersion": "13.0",
                         "ssh": {"direct": {"host": IP, "port": 41234, "username": "root"}}}
        if path.startswith("/api/v0/charges/"):
            return 200, {"results": self.charges, "count": len(self.charges)}
        return 404, None


def make_args(tmp_path, **extra):
    values = {"stage": "run", "boot_minutes": 30, "max_minutes": 0, "fetch_minutes": 10, "trace_minutes": 20,
              "disk_gb": 300, "stop_usd": 1000.0, "cpu_rule": "strict", "attempts": 2, "host_tries": 4,
              "ssh_key": "/nonexistent/key", "data": tmp_path, "pod_types": "", "runs": "", "version": "",
              "configs": "", "wait_minutes": 0, "poll_minutes": 10}
    values.update(extra)
    return argparse.Namespace(**values)


# --------------------------------------------------------------------------- hosts


def test_cpu_rules(launch, plan):
    assert launch.cpu_key("Xeon® Platinum 8462Y+") == launch.cpu_key("Intel(R) Xeon(R) Platinum 8462Y+") == "8462Y+"
    assert launch.cpu_key("AMD EPYC 7742 64-Core Processor") == "7742"
    assert launch.xeon_generation("INTEL(R) XEON(R) PLATINUM 8568Y+") == "5"
    assert launch.xeon_generation("AMD EPYC 9654 96-Core Processor") is None
    rank = launch.cpu_rank
    assert rank(plan, "H100-A", "Xeon® Platinum 8462Y+") == 0
    assert rank(plan, "H100-A", "Xeon® Platinum 8480+") is None
    assert rank(plan, "A100", "AMD EPYC 7742 64-Core Processor") == 0
    assert rank(plan, "A100", "AMD EPYC 7763 64-Core Processor") is None
    assert rank(plan, "H200", "INTEL(R) XEON(R) PLATINUM 8568Y+") == 0
    assert rank(plan, "H100-B", "Xeon® Platinum 8462Y+") is None  # H100-A's CPU
    assert rank(plan, "H100-B", "AMD EPYC 9654 96-Core Processor") == 0
    assert rank(plan, "H100-B", "Xeon® Platinum 8568Y+") == 1  # Intel, another generation
    assert rank(plan, "H100-B", "Xeon® Gold 6448Y") == 2  # Intel, the same generation, another model
    assert rank(plan, "H100-B", None) is None
    assert rank(plan, "H100-B", "AMD EPYC 7J13 64-Core Processor") == 0  # AMD, no model number in the name
    assert rank(plan, "H100-B", "Intel Xeon Processor (Sapphire Rapids)") is None  # could be H100-A's CPU


def test_host_problems(launch, plan):
    good = {"cpu_model": "AMD EPYC 7742 64-Core Processor", "gpu_names": ["NVIDIA A100-SXM4-80GB"] * 8,
            "driver_cuda": "13.0"}
    assert launch.host_problems(plan, "A100", good, "strict") == []
    wrong_cpu = {**good, "cpu_model": "AMD EPYC 7J13 64-Core Processor"}
    assert any("CPU" in p for p in launch.host_problems(plan, "A100", wrong_cpu, "strict"))
    assert launch.host_problems(plan, "A100", wrong_cpu, "any") == []
    old_driver = {**good, "driver_cuda": "12.8"}
    assert any("CUDA 12.8" in p for p in launch.host_problems(plan, "A100", old_driver, "strict"))
    assert any("CUDA None" in p for p in launch.host_problems(plan, "A100", {**good, "driver_cuda": None}, "any"))
    short = {**good, "gpu_names": ["NVIDIA A100-SXM4-80GB"] * 4}
    assert any("4 GPUs" in p for p in launch.host_problems(plan, "A100", short, "strict"))
    pcie = {**good, "gpu_names": ["NVIDIA A100 80GB PCIe"] * 8}
    assert any("plan needs 'NVIDIA A100-SXM4-80GB'" in p for p in launch.host_problems(plan, "A100", pcie, "strict"))


def test_vast_offers_filter_and_rank(launch, plan):
    # The filter alone. ``candidates`` then keeps only the first test's machines for H100-A.
    plan = json.loads(json.dumps(plan))
    plan["hosts"]["H100-A"]["machines"] = [160308, 160176]
    plan["hosts"]["filters"]["min_download_mbps"] = 1000
    offers = [offer(999, "Xeon® Platinum 8462Y+", 20.0), offer(160176, "Xeon® Platinum 8462Y+", 30.0),
              offer(501, "AMD EPYC 9654 96-Core Processor", 21.0), offer(502, "Xeon® Platinum 8568Y+", 19.0),
              offer(503, "Xeon® Gold 6448Y", 18.0), offer(504, "AMD EPYC 9554 64-Core Processor", 25.0),
              offer(505, "AMD EPYC 9654 96-Core Processor", 10.0, cuda=12.8),
              offer(506, "AMD EPYC 9654 96-Core Processor", 10.0, inet=500.0),
              offer(507, "AMD EPYC 9654 96-Core Processor", 10.0, gpus=4)]
    api = FakeCloud(offers)
    found = launch.vast_offers(api, plan, "H100-A", 300, set())
    assert [c["place"] for c in found] == [160176, 999]  # the plan's machine first, then the same CPU by price
    query = api.calls[0][2]
    assert query["cuda_max_good"] == {"gte": 13.0} and query["inet_down"] == {"gte": 1000}
    found = launch.vast_offers(api, plan, "H100-B", 300, {("vast", 501)})
    assert [c["place"] for c in found] == [504, 502, 503]  # AMD, then Intel of another generation, then the rest
    assert launch.vast_offers(FakeCloud([offer(1, "x", 1.0)]), plan, "H100-B", 300, set()) == []
    # H100-A's fallbacks still take the plan's CPU first, then any other by price
    for rule in ("loop", "any"):
        found = launch.vast_offers(api, plan, "H100-A", 300, set(), rule)
        assert [c["place"] for c in found] == [160176, 999, 503, 502, 501, 504]


def test_relaxed_cpu_rules_are_for_h100a_alone(launch, monkeypatch, tmp_path):
    monkeypatch.setattr(launch, "_apis", lambda *a, **k: pytest.fail("a provider was contacted"))
    base = ["run", "--spend", "--stop-usd", "100", "--cpu-rule", "loop", "--data",
            str(FOLLOW.parents[1] / "data" / "gpu-tp-followup")]
    for pod_types in ("A100", "H100-A,H200", ""):
        with pytest.raises(SystemExit, match="H100-A's fallback"):
            launch.main(base + (["--pod-types", pod_types] if pod_types else []))


def test_a_paid_run_refuses_battery_power(launch, monkeypatch):
    monkeypatch.setattr(launch, "_apis", lambda *a, **k: pytest.fail("a provider was contacted"))
    real = launch.on_battery
    monkeypatch.setattr(launch, "on_battery", lambda: True)
    with pytest.raises(SystemExit, match="on its battery"):
        launch.main(["run", "--spend", "--stop-usd", "100", "--stage", "l1", "--data",
                     str(FOLLOW.parents[1] / "data" / "gpu-tp-followup")])
    battery = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t6%; discharging;\n"
    mains = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t6%; charging;\n"
    monkeypatch.setattr(launch.sys, "platform", "darwin")
    for text, expected in ((battery, True), (mains, False)):
        fake = types.SimpleNamespace(run=lambda *a, _t=text, **k: types.SimpleNamespace(stdout=_t),
                                     SubprocessError=subprocess.SubprocessError)
        monkeypatch.setattr(launch, "subprocess", fake)
        assert real() is expected


def test_runpod_candidate_and_request(launch, plan, tmp_path):
    api = FakeCloud()
    found = launch.runpod_candidate(api, plan, "A100", {("runpod", "EU-RO-1")})
    assert found["centers"] == ["US-MO-1"] and found["rate"] == pytest.approx(2.19 * 8)
    assert launch.runpod_candidate(api, plan, "A100", {("runpod", "EU-RO-1"), ("runpod", "US-MO-1")}) is None
    run = launch.Launch(make_args(tmp_path), {"runpod": api}, "plan.json", plan, tmp_path, {})
    request = launch.create_request(run, found, "a100-x-run1-p1", "A100")
    assert request["gpu"] == {"id": "NVIDIA A100-SXM4-80GB", "count": 8, "minCudaVersion": "13.0"}
    assert request["dataCenterIds"] == ["US-MO-1"] and request["name"].startswith(launch.PREFIX)
    # Every pod type but H100-A goes to RunPod alone, even when Vast.ai has a host that would pass
    vast_api = FakeCloud([offer(160308, "Xeon® Platinum 8462Y+", 27.4)])
    both = {"vast": vast_api, "runpod": FakeCloud()}
    for pod_type in ("H100-B", "A100", "H200"):
        assert launch.candidates(both, plan, pod_type, 300, set(), "any")[0]["provider"] == "runpod"
    assert vast_api.calls == []


def test_h100a_goes_only_to_the_first_tests_machines(launch, plan):
    cpu = "Xeon® Platinum 8462Y+"
    offers = [offer(152562, cpu, 26.7, inet=92.0), offer(160308, cpu, 27.3), offer(160176, cpu, 27.4)]
    both = {"vast": FakeCloud(offers), "runpod": FakeCloud()}
    found = launch.candidates(both, plan, "H100-A", 300, set())
    assert [(c["provider"], c["place"]) for c in found] == [("vast", 160176), ("vast", 160308)]
    assert [c["place"] for c in launch.candidates(both, plan, "H100-A", 300, {("vast", 160176)})] == [160308]
    # Neither machine is free: the job waits, whatever else Vast.ai or RunPod has.
    assert launch.candidates({**both, "vast": FakeCloud(offers[:1])}, plan, "H100-A", 300, set(), "any") == []


# --------------------------------------------------------------------------- jobs and files


def test_jobs_follow_the_plan_order(launch, plan):
    jobs = launch.plan_jobs(plan, "run", [], [], "T")
    assert [(j["pod_type"], j["run"]) for j in jobs] == [
        ("H100-A", 1), ("H100-A", 2), ("A100", 1), ("A100", 2), ("H200", 1), ("H200", 2), ("H100-B", 1), ("H100-B", 2)]
    assert jobs[0]["name"] == "h100-a-T-run1" and jobs[0]["all_configs"] and len(jobs[0]["configs"]) == 44
    pilot = launch.plan_jobs(plan, "pilot", ["A100"], [], "T")
    assert len(pilot) == 1 and pilot[0]["name"] == "pilot-a100-T-run1"
    chosen = [c for c in plan["configs"] if c["id"] in pilot[0]["configs"]]
    assert chosen and all(c["workload"] == "llama31_8b" and c["tp"] in (1, 8) for c in chosen)
    only = launch.plan_jobs(plan, "run", ["H100-A"], [2], "T", version="v064")
    assert len(only) == 1 and not only[0]["all_configs"] and all("-v064-" in c for c in only[0]["configs"])
    for job in launch.plan_jobs(plan, "pilot", list(plan["pod_types"]), [1], "T"):
        # Without a list the pod measures everything its type has, as the A100 pilot did.
        everything = [c["id"] for c in plan["configs"] if c["pod_type"] == job["pod_type"]]
        assert not job["all_configs"] and len(job["configs"]) < len(everything)
    l1 = json.loads((DATA / "l1-plan.json").read_text())
    jobs = launch.plan_jobs(l1, "l1", [], [], "T")
    assert [j["name"] for j in jobs] == ["l1-l1-T-run1"] and len(jobs[0]["configs"]) == 32


def test_pod_files_match_the_harness_hashes(launch):
    measure_harness = {"measure.py": "tp_followup/measure.py", "profile_summary.py": "tp_followup/profile_summary.py",
                       "sampler.py": "tp_followup/sampler.py", "bandwidth.py": "tp_followup/bandwidth.py",
                       "probe/__init__.py": "tp_followup/probe/tp_decode_probe/__init__.py",
                       "probe/control.py": "tp_followup/probe/tp_decode_probe/control.py",
                       "probe/runtime.py": "tp_followup/probe/tp_decode_probe/runtime.py",
                       "measure_tp_decode.py": "measure_tp_decode.py", "tp_collectives.py": "tp_collectives.py",
                       "gpu_energy_protocol.py": "gpu_energy_protocol.py"}
    for plan_name in ("plan.json", "l1-plan.json"):
        files = launch.pod_files(plan_name)
        assert f"data/{plan_name}" in files and "data/requirements-v035.txt" in files
        assert "runpod_tp_decode.py" in files and "vast_tp_decode.py" in files
        for local, remote in measure_harness.items():
            path = FOLLOW / local.replace("probe/", "probe/tp_decode_probe/") if local.startswith("probe/") else (
                FOLLOW / local if (FOLLOW / local).exists() else FOLLOW.parent / local)
            assert files[remote] == path.read_bytes(), local


def test_start_command(launch, plan, tmp_path):
    run = launch.Launch(make_args(tmp_path), {}, "plan.json", plan, tmp_path, {})
    job = launch.plan_jobs(plan, "run", ["A100"], [1], "T")[0]
    line = launch.start_command(run, job, "runpod", 200, 50)
    assert "--config" not in line and "pod-run --pod-type A100 --run 1" in line and "export PATH" not in line
    assert "--guard-minutes 200" in line and "--cpu-rule strict" in line
    job = launch.plan_jobs(plan, "run", ["H100-A"], [1], "T", version="v064")[0]
    line = launch.start_command(run, job, "vast", 0, 50)
    assert line.startswith("export PATH=") and line.count("--config") == len(job["configs"])
    assert "--l1-checks" not in line
    l1_plan = json.loads((DATA / "l1-plan.json").read_text())
    run = launch.Launch(make_args(tmp_path, stage="l1"), {}, "l1-plan.json", l1_plan, tmp_path, {})
    job = launch.plan_jobs(l1_plan, "l1", ["L1"], [1], "T")[0]
    assert "--cpu-rule strict --l1-checks" in launch.start_command(run, job, "vast", 0, 50)


# --------------------------------------------------------------------------- one job


def test_run_job_retries(launch, plan, tmp_path, monkeypatch, quiet):
    run = launch.Launch(make_args(tmp_path), {}, "plan.json", plan, tmp_path, {})
    job = launch.plan_jobs(plan, "run", ["A100"], [1], "T")[0]
    seen = []

    def fake_candidates(apis, plan_, pod_type, disk_gb, excluded, cpu_rule):
        assert cpu_rule == run.args.cpu_rule
        seen.append(set(excluded))
        return [{"provider": "runpod", "place": None, "centers": ["A", "B"], "rate": 17.5}]

    def script(outcomes):
        queue = list(outcomes)

        def fake_run_pod(launch_, job_, candidate, index, state):
            outcome, place = queue.pop(0)
            return {"outcome": outcome, "place": place}
        return fake_run_pod

    monkeypatch.setattr(launch, "candidates", fake_candidates)
    monkeypatch.setattr(launch, "funds_problem", lambda *a: "")
    monkeypatch.setattr(launch, "run_pod", script([("slow setup", "A"), ("wrong host", "B"), ("finished", "C")]))
    assert launch.run_job(run, job) == "finished"
    # A slow data center and one with the wrong CPU are both left out for the rest of the job.
    assert seen == [set(), {("runpod", "A")}, {("runpod", "A"), ("runpod", "B")}]
    monkeypatch.setattr(launch, "run_pod", script([("failed", "A"), ("failed", "B")]))
    assert launch.run_job(run, job) == "failed"  # one repeat on a new pod, then stop
    monkeypatch.setattr(launch, "run_pod", script([("no ssh", None)] * 4))
    assert launch.run_job(run, job) == "failed"
    monkeypatch.setattr(launch, "run_pod", script([("left for collect", "A")]))
    assert launch.run_job(run, job) == "stopped"
    monkeypatch.setattr(launch, "candidates", lambda *a: [])
    assert launch.run_job(run, job) == "no host"


def test_run_job_waits_for_stock(launch, plan, tmp_path, monkeypatch, quiet):
    clock = {"now": 1000.0}
    naps = []

    def nap(seconds):
        naps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(launch, "wall_clock", lambda: clock["now"])
    monkeypatch.setattr(launch, "sleep", nap)
    monkeypatch.setattr(launch, "funds_problem", lambda *a: "")
    monkeypatch.setattr(launch, "run_pod", lambda *a: {"outcome": "finished", "place": "A"})
    job = launch.plan_jobs(plan, "run", ["A100"], [1], "T")[0]
    stock = [[], [], [{"provider": "runpod", "place": None, "centers": ["A"], "rate": 17.5}]]
    monkeypatch.setattr(launch, "candidates", lambda *a: stock.pop(0))
    run = launch.Launch(make_args(tmp_path, wait_minutes=30), {}, "plan.json", plan, tmp_path, {})
    assert launch.run_job(run, job) == "finished" and naps == [600, 600]  # stock came back after 20 minutes
    naps.clear()
    monkeypatch.setattr(launch, "candidates", lambda *a: [])
    run = launch.Launch(make_args(tmp_path, wait_minutes=25), {}, "plan.json", plan, tmp_path, {})
    assert launch.run_job(run, job) == "no host" and naps == [600, 600, 300]  # 25 minutes, then stop
    assert launch.main(["run", "--stop-usd", "1"]) == 0  # no --spend: the new options parse and nothing starts
    for bad in (["--poll-minutes", "0"], ["--poll-minutes", "nan"], ["--wait-minutes", "nan"], ["--wait-minutes", "-1"]):
        with pytest.raises(SystemExit):
            launch.main(["run", "--stop-usd", "1", *bad])


def test_run_job_waits_when_the_create_gets_no_pod(launch, plan, tmp_path, monkeypatch, quiet):
    clock = {"now": 1000.0}
    naps = []

    def nap(seconds):
        naps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(launch, "wall_clock", lambda: clock["now"])
    monkeypatch.setattr(launch, "sleep", nap)
    monkeypatch.setattr(launch, "funds_problem", lambda *a: "")
    listed = {"provider": "runpod", "place": None, "centers": ["A"], "rate": 17.5}
    monkeypatch.setattr(launch, "candidates", lambda *a: [listed])
    job = launch.plan_jobs(plan, "run", ["A100"], [1], "T")[0]
    full = {"outcome": "not created", "place": None, "error": 'RunPod did not create the pod (500): {"error": '
            '"There are no longer any instances available with the requested specifications."}'}
    outcomes = [full] * 5 + [{"outcome": "finished", "place": None}]
    monkeypatch.setattr(launch, "run_pod", lambda *a: outcomes.pop(0))
    run = launch.Launch(make_args(tmp_path, wait_minutes=60), {}, "plan.json", plan, tmp_path, {})
    # Five creates refused for capacity use no host tries (four allowed) and wait 10 minutes each.
    assert launch.run_job(run, job) == "finished" and naps == [600] * 5
    naps.clear()
    monkeypatch.setattr(launch, "run_pod", lambda *a: full)
    run = launch.Launch(make_args(tmp_path, wait_minutes=25), {}, "plan.json", plan, tmp_path, {})
    assert launch.run_job(run, job) == "no host" and naps == [600, 600, 300]
    naps.clear()
    outcomes[:] = [{"outcome": "no ssh", "place": None}, full] + [{"outcome": "no ssh", "place": None}] * 3
    monkeypatch.setattr(launch, "run_pod", lambda *a: outcomes.pop(0))
    run = launch.Launch(make_args(tmp_path, wait_minutes=25), {}, "plan.json", plan, tmp_path, {})
    assert launch.run_job(run, job) == "failed" and naps == [600]  # a pod that came up still uses a host try
    naps.clear()
    other = {"outcome": "not created", "place": None, "error": "RunPod did not create the pod (400): bad gpuTypeIds"}
    monkeypatch.setattr(launch, "run_pod", lambda *a: other)
    run = launch.Launch(make_args(tmp_path, wait_minutes=25), {}, "plan.json", plan, tmp_path, {})
    assert launch.run_job(run, job) == "failed" and naps == []  # any other refusal: four quick host tries, as before


def test_spend_stop(launch, plan, tmp_path, monkeypatch, quiet):
    entry = {"pod": "old", "provider": "runpod", "id": "p1", "outcome": "finished", "rate_usd_per_hour": 99.0,
             "created_utc": "2026-12-11T00:00:00Z", "deleted_utc": "2026-12-11T10:00:00Z"}
    (tmp_path / launch.LEDGER).write_text(json.dumps(entry) + "\n")
    assert launch.spent(tmp_path) == (pytest.approx(990.0), pytest.approx(990.0))
    api = FakeCloud()
    run = launch.Launch(make_args(tmp_path), {"runpod": api}, "plan.json", plan, tmp_path, {})
    candidate = launch.runpod_candidate(api, plan, "H100-B", set())
    assert "passes the stop of $1000.00" in launch.funds_problem(run, candidate, "H100-B")
    job = launch.plan_jobs(plan, "run", ["H100-B"], [1], "T")[0]
    assert launch.run_job(run, job) == "stopped"
    assert ("POST", "/pods") not in {c[:2] for c in api.calls}  # nothing was created
    (tmp_path / launch.BILLED).write_text(json.dumps({"runpod:p1": {"usd": 120.0}}))
    assert launch.spent(tmp_path) == (pytest.approx(120.0), 0.0)  # the provider's own figure replaces the estimate
    assert launch.funds_problem(run, candidate, "H100-B") == ""


def run_tar(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in files.items():
            member = tarfile.TarInfo(f"./{name}")
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return buffer.getvalue()


def run_files(extra: bytes = b"") -> dict[str, bytes]:
    trials = b'{"config_id": "a", "trial": 0}\n'
    manifest = {"files_sha256": {"trials.jsonl": hashlib.sha256(trials).hexdigest(), "spans.jsonl": None},
                "files_bytes": {"trials.jsonl": len(trials), "spans.jsonl": None}}
    return {"trials.jsonl": trials + extra, "manifest.json": json.dumps(manifest).encode()}


def test_manifest_check_uses_the_recorded_prefix(launch):
    assert launch.manifest_problems(run_files()) == []
    assert launch.manifest_problems(run_files(b'{"late": 1}\n')) == []  # lines after the last manifest are ignored
    broken = run_files()
    broken["trials.jsonl"] = broken["trials.jsonl"].replace(b"0", b"1")
    assert launch.manifest_problems(broken) == ["trials.jsonl does not match the manifest"]
    assert launch.manifest_problems({"trials.jsonl": b""}) == ["no manifest.json"]


class FakeSsh:
    """Answers the launcher's shell lines. ``traces`` False makes the trace copy fail."""

    def __init__(self, launch, files, code=0, traces=True):
        self.launch, self.files, self.code, self.traces, self.lines = launch, files, code, traces, []

    def __call__(self, target, command, timeout=120, data=None, stdout=subprocess.PIPE):
        self.lines.append(command)
        ok = lambda out=b"": subprocess.CompletedProcess(command, 0, out, b"")  # noqa: E731
        if command == "true" or data is not None:
            return ok()
        if "pod-guard" in command:
            return ok(self.launch.vast.GUARD_STARTED.encode() + b"\n")
        if "pod-run" in command:
            return ok(self.launch.pods.STARTED.encode() + b"\n")
        if "tp-decode-exit" in command:
            return ok(f"tp-decode-exit={self.code}\n".encode())
        if command.startswith("tar -C") and "/results/" in command:
            return ok(run_tar(self.files))
        if command.startswith("cat ") and "pod-side.json" in command:
            return ok(json.dumps({"exit_code": self.code}).encode())
        if command.startswith("cat "):
            return ok(f"log line from {IP}\n".encode())
        if "/traces" in command:
            if self.traces:
                stdout.write(b"trace bytes")
                return ok()
            return subprocess.CompletedProcess(command, 255, b"", f"ssh: connect to host {IP} port 41234".encode())
        raise AssertionError(command)


def test_run_pod_records_no_address_and_survives_a_failed_trace_copy(launch, plan, tmp_path, monkeypatch, quiet):
    api = FakeCloud()
    ssh = FakeSsh(launch, run_files(), traces=False)
    monkeypatch.setattr(launch.pods, "ssh", ssh)
    run = launch.Launch(make_args(tmp_path), {"runpod": api}, "plan.json", plan, tmp_path, {"a.py": b"x"})
    jobs = launch.plan_jobs(plan, "run", ["H100-B"], [1, 2], "T")
    assert launch.run_job(run, jobs[0]) == "finished"
    assert launch.run_job(run, jobs[1]) == "finished"  # the chain goes on after a failed trace copy
    record = json.loads((tmp_path / "raw" / jobs[0]["name"] / "p1" / "pod.json").read_text())
    assert record["outcome"] == "finished" and record["deleted"] and record["fetched"]["traces"].startswith("not copied")
    assert (tmp_path / "runs" / jobs[0]["name"] / "trials.jsonl").exists()
    assert record["provider"] == "runpod" and record["place"] == "US-MO-1" and "ssh" not in record["host"]
    assert record["request"]["gpu"]["id"] == "NVIDIA H100 80GB HBM3" and record["request"]["cloud"] == "SECURE"
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert IP not in path.read_text(errors="replace"), path
    ledger = launch.read_ledger(tmp_path)
    assert [e["outcome"] for e in ledger] == ["finished", "finished"]
    assert ledger[0]["rate_usd_per_hour"] == pytest.approx(2.19 * 8) and ledger[0]["transfer_usd"] == 0.0
    assert ledger[0]["balance_before"] == 500.0 and ledger[0]["deleted_utc"]
    assert api.deleted == {"rp1", "rp2"}
    assert not any("pod-guard" in line for line in ssh.lines)  # RunPod's guard starts with the run on the pod
    assert any("--guard-minutes" in line and "--guard-minutes 0 " not in line for line in ssh.lines)


def test_run_pod_slow_setup_is_deleted_and_not_an_attempt(launch, plan, tmp_path, monkeypatch, quiet):
    api = FakeCloud()
    monkeypatch.setattr(launch.pods, "ssh", FakeSsh(launch, run_files(), code=launch.SLOW_SETUP))
    run = launch.Launch(make_args(tmp_path, host_tries=1), {"runpod": api}, "plan.json", plan, tmp_path, {})
    job = launch.plan_jobs(plan, "run", ["H100-B"], [1], "T")[0]
    assert launch.run_job(run, job) == "failed"
    record = json.loads((tmp_path / "raw" / job["name"] / "p1" / "pod.json").read_text())
    assert record["outcome"] == "slow setup" and record["deleted"] and api.deleted == {"rp1"}
    assert not (tmp_path / "runs" / job["name"]).exists()  # nothing from a slow pod enters the runs


def test_a_local_error_while_copying_keeps_the_pod_for_collect(launch, plan, tmp_path, monkeypatch, quiet):
    api = FakeCloud()
    monkeypatch.setattr(launch.pods, "ssh", FakeSsh(launch, run_files()))

    def disk_full(files):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(launch, "manifest_problems", disk_full)
    run = launch.Launch(make_args(tmp_path), {"runpod": api}, "plan.json", plan, tmp_path, {})
    job = launch.plan_jobs(plan, "run", ["H100-B"], [1], "T")[0]
    with pytest.raises(OSError):
        launch.run_job(run, job)
    record = json.loads((tmp_path / "raw" / job["name"] / "p1" / "pod.json").read_text())
    assert record["outcome"] == "left for collect" and record["deleted"] is False and api.deleted == set()
    assert "No space left" in record["error"]


def test_h100a_runs_on_vast_with_its_own_guard(launch, plan, tmp_path, monkeypatch, quiet):
    """H100-A end to end on Vast.ai: the right machine, the guard, the copy-back, the cost and the delete."""
    cpu = "Xeon® Platinum 8462Y+"
    api = FakeCloud([{**offer(152562, cpu, 26.7), "inet_down_cost": 0.01}, {**offer(160176, cpu, 27.4),
                                                                            "inet_down_cost": 0.01}])
    ssh = FakeSsh(launch, run_files())
    monkeypatch.setattr(launch.pods, "ssh", ssh)
    run = launch.Launch(make_args(tmp_path), {"vast": api, "runpod": FakeCloud()}, "plan.json", plan, tmp_path, {})
    run.public_key = "ssh-ed25519 key"
    job = launch.plan_jobs(plan, "run", ["H100-A"], [1], "T")[0]
    assert launch.run_job(run, job) == "finished"
    record = json.loads((tmp_path / "raw" / job["name"] / "p1" / "pod.json").read_text())
    assert record["provider"] == "vast" and record["place"] == 160176 and record["deleted"]
    assert record["request"]["image"] == launch.pods.IMAGE  # the image of the RunPod pods
    assert api.deleted == {700} and run.apis["runpod"].calls == []
    assert any("pod-guard" in line for line in ssh.lines)
    assert any("pod-run" in line and "--guard-minutes 0 " in line for line in ssh.lines)
    (entry,) = launch.read_ledger(tmp_path)
    assert entry["rate_usd_per_hour"] == pytest.approx(27.4)
    assert entry["transfer_usd"] == pytest.approx(0.01 * launch.vast.TRANSFER_GB)
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert IP not in path.read_text(errors="replace"), path
    # Credit that does not cover the whole limit creates nothing.
    poor = launch.Launch(make_args(tmp_path), {"vast": FakeCloud(api.offers, credit=50.0)}, "plan.json", plan, tmp_path, {})
    assert launch.run_job(poor, job) == "stopped"
    assert not any("/asks/" in c[1] for c in poor.apis["vast"].calls)


def test_a_pod_found_by_name_enters_the_ledger(launch, tmp_path, monkeypatch, quiet):
    # The create had no answer, the pod exists all the same, and the balance read after the delete fails.
    monkeypatch.setattr(launch, "_named", lambda provider, api, label: ["pod9"])
    monkeypatch.setattr(launch, "_delete", lambda provider, api, pod_id: True)
    monkeypatch.setattr(launch, "balance", lambda provider, api: float("not a number"))
    record = {"job": "j", "pod": "j-p1", "stage": "run", "pod_type": "A100", "run": 1, "provider": "runpod",
              "id": None, "place": None, "quoted_rate_usd_per_hour": 17.5, "balance_before": 500.0,
              "create_sent_utc": "2026-12-11T00:00:00Z", "exit_code": None, "outcome": "not created"}
    state = {"record": record, "raw_dir": tmp_path / "raw" / "j" / "p1", "api": object(), "provider": "runpod",
             "label": "j-p1", "pod_id": None, "answer": "none", "keep": False, "cleaned": False, "data": tmp_path}
    launch.clean_up(state)
    (entry,) = launch.read_ledger(tmp_path)
    assert entry["id"] == "pod9" and entry["created_utc"] == "2026-12-11T00:00:00Z" and entry["deleted"]
    assert entry["balance_after"] is None and entry["rate_usd_per_hour"] == 17.5


# --------------------------------------------------------------------------- ledger


def test_billed_amounts(launch):
    entry = {"provider": "runpod", "id": "pod1", "created_utc": "2026-12-11T00:00:00Z",
             "deleted_utc": "2026-12-11T02:00:00Z"}
    api = FakeCloud(billing=[{"podId": "pod1", "totalAmount": 20.5}, {"podId": "pod1", "totalAmount": 14.0},
                             {"podId": "other", "totalAmount": 99.0}])
    assert launch.runpod_billed(api, entry)["usd"] == pytest.approx(34.5)
    assert "podId=pod1" in api.calls[0][1]
    assert launch.runpod_billed(FakeCloud(), entry)["usd"] is None
    api = FakeCloud(charges=[{"source": "instance-7001", "amount": 30.25}, {"source": "instance-70012", "amount": 5.0},
                             {"source": "instance-1234", "amount": 7.0}])
    assert launch.vast_billed(api, {**entry, "provider": "vast", "id": 7001})["usd"] == pytest.approx(30.25)


# --------------------------------------------------------------------------- on the pod


def pod_args(tmp_path, **extra):
    values = {"work": str(tmp_path / "work"), "run_name": "job", "guard_minutes": 0, "idle_minutes": 0,
              "pod_type": "H100-A", "plan_name": "plan.json", "run": 1, "cpu_rule": "strict", "config": [],
              "setup_limit_minutes": 45, "l1_checks": False}
    values.update(extra)
    return argparse.Namespace(**values)


@pytest.fixture
def remote(launch, tmp_path, monkeypatch):
    folder = tmp_path / "remote"
    (folder / "data").mkdir(parents=True)
    for name in ("plan.json", "l1-plan.json"):
        (folder / "data" / name).write_bytes((DATA / name).read_bytes())
    monkeypatch.setattr(launch, "REMOTE", str(folder))
    return folder


def pod_steps(launch, calls, host=None, slow=None, loop_s=0.51):
    host = host or {"cpu_model": "Intel(R) Xeon(R) Platinum 8462Y+", "gpu_names": ["NVIDIA H100 80GB HBM3"] * 8,
                    "driver_cuda": "13.2"}

    def build(work, uv, version, plan_, record, limit_s):
        calls.append(("build", version, limit_s))
        if slow == "environment":
            raise launch.SlowSetup("uv pip sync ran past the limit")
        return Path(f"/venv-{version}/bin/python")

    def weights(work, uv, plan_name, workloads, record, limit_s):
        calls.append(("weights", tuple(workloads), limit_s))
        if slow == "weights":
            raise launch.SlowSetup("pod-fetch ran past the limit")

    def measure(command, env):
        calls.append(("measure", command))
        return 0

    return {"read_host": lambda: host, "pinned_uv": lambda work, limit_s: "uv", "build_env": build,
            "cpu_loop_seconds": lambda python, n: loop_s, "fetch_weights": weights, "measure": measure}


def pod_result(tmp_path):
    results = tmp_path / "work" / "results"
    return (int((results / "job.exit_code").read_text()), json.loads((results / "job.pod-side.json").read_text()))


def test_pod_run_measures_with_both_environments(launch, tmp_path, remote):
    calls = []
    assert launch.pod_run(pod_args(tmp_path), pod_steps(launch, calls)) == 0
    assert [c[:2] for c in calls[:2]] == [("build", "v064"), ("build", "v035")] and calls[0][2] == 45 * 60
    assert calls[2] == ("weights", ("llama31_70b", "llama31_8b"), 45 * 60)
    command = calls[3][1]
    assert command[0] == "/venv-v064/bin/python" and "--config" not in command
    assert command[command.index("--expect-cpu") + 1] == "Intel(R) Xeon(R) Platinum 8462Y+"
    assert "v064=/venv-v064/bin/python" in command and "v035=/venv-v035/bin/python" in command
    code, side = pod_result(tmp_path)
    assert code == 0 and "error" not in side
    calls.clear()  # a 0.6.4-only run builds one environment and passes its configurations
    only = [c["id"] for c in json.loads((DATA / "plan.json").read_text())["configs"]
            if c["pod_type"] == "H100-A" and c["version"] == "v064" and c["workload"] == "llama31_8b"]
    assert launch.pod_run(pod_args(tmp_path, config=only), pod_steps(launch, calls)) == 0
    assert [c[1] for c in calls if c[0] == "build"] == ["v064"] and calls[1][1] == ("llama31_8b",)
    assert calls[2][1].count("--config") == len(only) and not any("v035=" in a for a in calls[2][1])


def test_pod_run_l1_checks_follow_a_good_measurement(launch, tmp_path, remote):
    host = {"cpu_model": "AMD EPYC 9654 96-Core Processor", "gpu_names": ["NVIDIA H100 80GB HBM3"] * 2,
            "driver_cuda": "13.0"}
    calls = []
    args = pod_args(tmp_path, pod_type="L1", plan_name="l1-plan.json", l1_checks=True)
    assert launch.pod_run(args, pod_steps(launch, calls, host=host)) == 0
    measured = [c[1] for c in calls if c[0] == "measure"]
    assert len(measured) == 2 and measured[0][1].endswith("/measure.py") and measured[1][1].endswith("/l1_checks.py")
    assert measured[1][measured[1].index("--out") + 1] == measured[0][measured[0].index("--out") + 1]
    assert "v064=/venv-v064/bin/python" in measured[1] and "v035=/venv-v035/bin/python" in measured[1]
    assert "l1 checks" in pod_result(tmp_path)[1]["seconds"]
    steps = pod_steps(launch, [], host=host)
    steps["measure"] = lambda command, env: 1 if command[1].endswith("l1_checks.py") else 0
    assert launch.pod_run(args, steps) == launch.FAILED["l1 checks"]
    assert pod_result(tmp_path)[1]["error"].startswith("l1 checks")
    steps["measure"] = lambda command, env: 3  # a failed measurement skips the checks
    assert launch.pod_run(args, steps) == 3


def test_pod_run_wrong_host_and_slow_setup(launch, tmp_path, remote):
    calls = []
    wrong = {"cpu_model": "Intel(R) Xeon(R) Platinum 8480+", "gpu_names": ["NVIDIA H100 80GB HBM3"] * 8,
             "driver_cuda": "13.2"}
    assert launch.pod_run(pod_args(tmp_path), pod_steps(launch, calls, host=wrong)) == launch.WRONG_HOST
    assert calls == []  # nothing was installed on the wrong host
    code, side = pod_result(tmp_path)
    assert code == launch.WRONG_HOST and "8480+" in side["error"]
    assert launch.pod_run(pod_args(tmp_path, cpu_rule="loop"), pod_steps(launch, calls, host=wrong, loop_s=0.60)) == \
        launch.WRONG_HOST  # the 24-hour fallback: any CPU whose loop is within 10%, here 18% slower
    assert "CPU loop" in pod_result(tmp_path)[1]["error"]
    assert launch.pod_run(pod_args(tmp_path, cpu_rule="loop"), pod_steps(launch, calls, host=wrong, loop_s=0.53)) == 0
    for step in ("environment", "weights"):
        assert launch.pod_run(pod_args(tmp_path), pod_steps(launch, [], slow=step)) == launch.SLOW_SETUP
        assert pod_result(tmp_path)[1]["error"].startswith(step)
    # a crash while reading the host is a failure that counts as an attempt, and not a wrong host
    steps = pod_steps(launch, [], host={})
    steps["read_host"] = lambda: (_ for _ in ()).throw(FileNotFoundError("nvidia-smi"))
    assert launch.pod_run(pod_args(tmp_path), steps) == launch.FAILED["host"]
    assert launch.outcome_of(launch.FAILED["host"]) == "failed" and "nvidia-smi" in pod_result(tmp_path)[1]["error"]


def test_run_limited_kills_a_slow_command(launch):
    began = monotonic()
    with pytest.raises(launch.SlowSetup):
        launch.run_limited(["sleep", "30"], dict(os.environ), monotonic() + 0.5)
    assert monotonic() - began < 5
    assert launch.run_limited(["echo", "hi"], dict(os.environ), monotonic() + 30, capture=True) == "hi\n"
    with pytest.raises(subprocess.CalledProcessError):
        launch.run_limited(["false"], dict(os.environ), monotonic() + 30)


def test_scrub(launch):
    assert launch.scrub(f"ssh: connect to host {IP} port 22") == "ssh: connect to host <address> port 22"
    assert launch.scrub("driver 580.65.06, torch 2.14.0") == "driver 580.65.06, torch 2.14.0"
    assert launch.scrub(f"Connection closed by {IP}.") == "Connection closed by <address>."
    assert launch.scrub("version 1.2.3.4.5 and 10.0.0.1<0>") == "version 1.2.3.4.5 and <address><0>"
    assert launch.scrub("from fe80::1c2:3ff:fe4d:5e6f and 2001:db8:85a3:0:0:8a2e:370:7334") == \
        "from <address> and <address>"
    kept = "c10::Error at 13:23:10, std::move, aten::add"
    assert launch.scrub(kept) == kept


def test_ledger_estimates_a_pod_still_running(launch, tmp_path):
    entry = {"pod": "p", "provider": "vast", "id": 1, "rate_usd_per_hour": 10.0, "created_utc": "2026-12-11T00:00:00Z",
             "deleted_utc": None}
    (tmp_path / launch.LEDGER).write_text(json.dumps(entry) + "\n")
    now = datetime(2026, 12, 11, 3, 0, tzinfo=timezone.utc)
    assert launch.spent(tmp_path, now) == (pytest.approx(30.0), pytest.approx(30.0))


@pytest.mark.parametrize("stage, given, expected", [("l1", None, 1), ("pilot", None, 1), ("run", None, 2),
                                                    ("l1", 2, 2)])
def test_attempts_default_by_stage(launch, monkeypatch, stage, given, expected):
    seen = {}
    monkeypatch.setattr(launch, "cmd_run", lambda args: seen.setdefault("attempts", args.attempts) and 0)
    argv = ["run", "--stage", stage, "--pod-types", "H100-A", "--stop-usd", "100"]
    launch.main(argv + (["--attempts", str(given)] if given else []))
    assert seen["attempts"] == expected


def test_sweep_touches_only_this_launchers_pods(launch, monkeypatch, capsys):
    deleted = []
    monkeypatch.setattr(launch, "_apis", lambda providers, need: {"vast": "V", "runpod": "R"})
    monkeypatch.setattr(launch.vast, "list_instances", lambda api: [
        {"id": 1, "label": launch.PREFIX + "a100-run1-p1"}, {"id": 2, "label": "someone-else"}])
    monkeypatch.setattr(launch.pods, "ask", lambda api, method, path, body=None: (200, {"pods": [
        {"id": "x", "name": "pcqm-final-a100"}, {"id": "y", "name": launch.PREFIX + "h100a-run1-p1"}]}))
    monkeypatch.setattr(launch, "_delete", lambda provider, api, pod_id: deleted.append((provider, pod_id)) or True)
    args = argparse.Namespace(delete=True)
    assert launch.cmd_sweep(args) == 0
    assert deleted == [("vast", 1), ("runpod", "y")]
    # a provider whose list cannot be read, or that could not be checked at all, fails the sweep by name
    deleted.clear()
    monkeypatch.setattr(launch.pods, "ask", lambda *a, **k: (500, None))
    assert launch.cmd_sweep(args) == 1 and deleted == [("vast", 1)]
    assert "runpod: the pod list could not be read" in capsys.readouterr().out
    monkeypatch.setattr(launch, "_apis", lambda providers, need: {"runpod": "R"})
    assert launch.cmd_sweep(argparse.Namespace(delete=False)) == 1
    assert "vast: the pod list could not be read" in capsys.readouterr().out


@pytest.mark.parametrize("code, folder", [(0, "pilot-runs/J"), (70, "raw/J/collect/partial")])
def test_collect_follows_the_pods_stage_and_closes_its_ledger_line(launch, tmp_path, monkeypatch, quiet, code,
                                                                   folder):
    (tmp_path / "raw" / "J" / "p1").mkdir(parents=True)
    (tmp_path / "raw" / "J" / "p1" / "pod.json").write_text(json.dumps({"provider": "runpod", "id": "x",
                                                                         "stage": "pilot"}))
    (tmp_path / launch.LEDGER).write_text(json.dumps({"provider": "runpod", "id": "x", "deleted": False,
                                                      "deleted_utc": None, "outcome": "left for collect",
                                                      "created_utc": "2026-12-11T00:00:00Z"}) + "\n")
    fetched = []
    monkeypatch.setattr(launch, "_apis", lambda providers, need: {"runpod": "R"})
    monkeypatch.setattr(launch.pods, "ask", lambda api, method, path, body=None: (200, {"id": "x"}))
    monkeypatch.setattr(launch.pods, "_target", lambda pod, key: {"host": "h"})
    monkeypatch.setattr(launch.pods, "wait_done", lambda api, pod_id, target, job, minutes: (code, ""))
    monkeypatch.setattr(launch, "fetch_run", lambda target, job, run_dir, raw_dir, *a: fetched.append(run_dir) or {})
    monkeypatch.setattr(launch, "_delete", lambda provider, api, pod_id: True)
    args = argparse.Namespace(data=tmp_path, stage="run", provider="runpod", pod="x", job="J", ssh_key="k",
                              fetch_minutes=1, trace_minutes=1)
    assert launch.cmd_collect(args) == 0
    assert fetched == [tmp_path / folder]
    (entry,) = launch.read_ledger(tmp_path)
    assert entry["deleted"] and entry["deleted_utc"] and entry["exit_code"] == code
    assert entry["outcome"] == ("finished" if code == 0 else "failed")


def test_the_spend_estimate_counts_vast_downloads(launch, tmp_path):
    entry = {"pod": "p", "provider": "vast", "id": 1, "rate_usd_per_hour": 10.0, "transfer_usd": 2.0,
             "created_utc": "2026-12-11T00:00:00Z", "deleted_utc": "2026-12-11T01:00:00Z"}
    (tmp_path / launch.LEDGER).write_text(json.dumps(entry) + "\n")
    assert launch.spent(tmp_path) == (pytest.approx(12.0), pytest.approx(12.0))


def test_the_scan_finds_addresses_outside_raw_and_the_lock_versions(launch, tmp_path, capsys):
    (tmp_path / "requirements-v064.txt").write_text("nvidia-cudnn-cu12==9.1.0.70\npartial-json-parser==0.2.1.1.post7\n")
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text('{"nvidia-cudnn-cu12": "9.1.0.70", "partial-json-parser": "0.2.1.1.post7",'
                                       ' "master": "127.0.0.1", "c10::Error": 1}\n')
    assert launch.main(["scan", "--data", str(tmp_path)]) == 0
    assert "no addresses" in capsys.readouterr().out

    (run / "spans.jsonl").write_text('{"a": 1}\n{"nccl": "Using eth0:10.1.2.3<0>"}\n')
    with gzip.open(run / "sampler.csv.gz", "wt") as handle:
        handle.write("t,gpu\nfe80::1:2,0\n")
    (tmp_path / "raw" / "job" / "p1").mkdir(parents=True)
    (tmp_path / "raw" / "job" / "p1" / "pod.log").write_text("ssh root@203.0.113.9\n")
    assert launch.main(["scan", "--data", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "runs/r1/spans.jsonl:2: 10.1.2.3" in out
    assert "runs/r1/sampler.csv.gz:2: fe80::1:2" in out
    assert "203.0.113.9" not in out and "9.1.0.70" not in out and "127.0.0.1" not in out
    assert "2 addresses found" in out
