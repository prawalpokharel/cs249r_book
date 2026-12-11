"""Tests for the RunPod launcher of the tensor-parallel decode test (paper/scripts/runpod_tp_decode.py).

No pod is created and nothing leaves this machine. A fake RunPod API and a fake ssh
stand in for the real ones, so every path from pod creation to deletion runs here.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import http.server
import importlib.util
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
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

PAPER = Path(__file__).resolve().parents[1] / "paper"
SCRIPTS = PAPER / "scripts"
DATA = PAPER / "data" / "gpu-tp-decode"
PLAN = json.loads((DATA / "plan.json").read_text())
MODAL_SOURCE = (SCRIPTS / "modal_tp_decode.py").read_text()


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launcher = _load("runpod_tp_decode")
ONE = ["--devices", "H200", "--workloads", "llama31_8b", "--only", "1"]
TWO = ["--devices", "H200", "--workloads", "llama31_8b"]
REHEARSE = ["run", "--spend", "--rehearse", "--devices", "A100", "--workloads", "llama31_8b", "--only", "1"]
TARGET = {"host": "203.0.113.5", "port": 10022, "user": "root", "key": ""}


@pytest.fixture(autouse=True)
def no_real_runpod(monkeypatch):
    """A test that forgets its fake reaches a closed local port, never RunPod."""
    monkeypatch.setattr(launcher, "API", "http://127.0.0.1:9/v2")
    monkeypatch.setattr(launcher, "keep_awake", lambda: None)


# --------------------------------------------------------------------------- fakes


class Clock:
    """Time that passes only when the launcher sleeps."""

    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def monotonic(self) -> float:
        return self.now


class FakeRunPod:
    """Answers the API calls the launcher makes and remembers them."""

    def __init__(self):
        self.calls, self.pods, self.unexpected = [], {}, []
        self.stock, self.create_status, self.delete_status, self.ssh_ready = "HIGH", 201, 204, True
        self.balance, self.keys, self.interrupt_create = 500.0, ["ssh-ed25519 AAAA test"], False

    def call(self, method: str, path: str, body: dict | None = None):
        self.calls.append((method, path, body))
        if path.startswith("/catalog/gpus/"):
            centers = [] if self.stock == "NONE" else [{"id": "US-TX-4", "availability": "MEDIUM"}]
            return 200, {"availability": self.stock, "price": {"secure": 4.39}, "maxCount": {"secure": 8},
                         "dataCenters": centers}
        if (method, path) == ("POST", "/pods"):
            if 400 <= self.create_status < 500:
                return self.create_status, {"error": "the account is at its GPU limit"}
            pod_id = f"pod{len(self.calls)}"
            direct = {"host": TARGET["host"], "port": TARGET["port"], "username": "root"} if self.ssh_ready else None
            self.pods[pod_id] = {"id": pod_id, "name": body["name"], "status": "RUNNING", "cost": 35.12,
                                 "dataCenterId": "US-TX-4", "cudaVersion": "13.2", "gpu": body["gpu"],
                                 "ssh": {"direct": direct}}
            if self.interrupt_create:
                raise KeyboardInterrupt
            if self.create_status != 201:  # RunPod made the pod and its answer was an error
                return self.create_status, "<html>gateway timeout</html>"
            return 201, self.pods[pod_id]
        if (method, path) == ("GET", "/pods"):
            return 200, {"pods": list(self.pods.values())}
        if (method, path) == ("GET", "/billing/balance"):
            return 200, {"balanceAmount": self.balance, "billingMode": "PREPAID"}
        if (method, path) == ("GET", "/account/ssh-keys"):
            return 200, {"keys": self.keys}
        if path.startswith("/pods/"):
            pod_id = path.split("/")[2]
            if pod_id not in self.pods:
                return 404, {"error": "not found"}
            if method == "GET":
                return 200, self.pods[pod_id]
            if method == "DELETE" and self.delete_status == 204:
                del self.pods[pod_id]
                return 204, None
            if method == "DELETE":
                return self.delete_status, {"error": "try later"}
        self.unexpected.append((method, path))
        return 500, None

    def made(self, method: str) -> list:
        return [call for call in self.calls if call[0] == method]


def _tar(files: dict[str, bytes], unsafe: bool = False) -> bytes:
    """A tar as ``tar -C dir -cf - .`` writes it, optionally with members that must never be extracted."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        folder = tarfile.TarInfo(".")
        folder.type = tarfile.DIRTYPE
        tar.addfile(folder)
        names = {f"./{name}": data for name, data in files.items()}
        if unsafe:
            names.update({"../escape.txt": b"x", "./sub/inner.txt": b"x", "/abs.txt": b"x"})
        for name, data in names.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
        if unsafe:
            link = tarfile.TarInfo("./link")
            link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tar.addfile(link)
    return buffer.getvalue()


# One marker per ssh command the launcher sends, for FakePod.fail.
UPLOAD, START, POLL = "tar -C /root/tp-decode -xf", "pod-run", "tp-decode-alive"
COPY = "tar -C /root/tp-decode-work/results/"


class FakePod:
    """Answers the ssh commands the launcher sends to a pod."""

    def __init__(self, runpod: FakeRunPod):
        self.runpod, self.commands, self.uploaded = runpod, [], {}
        self.exit_code, self.polls_before_done, self.fail, self.refuse_key, self.unsafe = 0, 2, None, False, False
        self.dead, self.noise, self.self_delete, self.no_traces = False, b"", True, False
        self.run_files = {"manifest.json": b"{}", "trials.jsonl": b"{}\n"}
        self.pod_side = {"seconds": {"environment": 150.0, "weights": 40.0, "measurement": 2000.0},
                         "host": {"cpu_count": 64, "memory_bytes": 1000 * 2**30, "dev_shm_bytes": 500 * 2**30,
                                  "disk_free_bytes": None}}

    def __call__(self, target, command, timeout=120, data=None, stdout=subprocess.PIPE):
        self.commands.append(command)

        def answer(code=0, out=b"", err=b""):
            return subprocess.CompletedProcess(["ssh"], code, out, err)

        if self.fail and self.fail in command:
            return answer(255, err=b"connection lost")
        if command == "true":
            return answer(255, err=b"root@host: Permission denied (publickey).") if self.refuse_key else answer()
        if data is not None:
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                self.uploaded = {member.name: (member, tar.extractfile(member).read()) for member in tar.getmembers()}
            return answer()
        if START in command:
            return answer(out=f"{launcher.STARTED}\n".encode())
        if "pod-guard" in command and self.self_delete:  # the pod deletes itself
            self.runpod.pods.clear()
            return answer(out=b"asked RunPod to delete pod: HTTP 204")
        if "pod-guard" in command:
            return answer(1, out=b"asked RunPod to delete pod: HTTP 403")
        if POLL in command:
            if self.dead:
                return answer(out=b"tp-decode-dead\n")
            if self.polls_before_done > 0:
                self.polls_before_done -= 1
                return answer(out=b"tp-decode-alive\nDownloading the weights\n")
            return answer(out=self.noise + f"tp-decode-exit={self.exit_code}\n".encode())
        if COPY in command:
            return answer(out=_tar(self.run_files, self.unsafe))
        if command.startswith("tar -C") and "/profiles" in command:
            if self.no_traces:
                return answer(255, err=b"timed out")
            stdout.write(_tar({"trace.json.gz": b"t"}))
            return answer()
        if command.startswith("cat ") and command.rstrip("'").endswith(".pod-side.json"):
            return answer(out=json.dumps(self.pod_side).encode())
        if command.startswith("cat ") and command.rstrip("'").endswith(".log"):
            return answer(out=b"log line\n")
        raise AssertionError(f"unexpected ssh command: {command}")

    def sent(self, marker: str) -> list[str]:
        return [command for command in self.commands if marker in command]


def _copy_data(folder: Path) -> Path:
    data = folder / "gpu-tp-decode"
    data.mkdir()
    for name in (*launcher.PLANS, launcher.REQUIREMENTS):
        shutil.copy(DATA / name, data / name)
    return data


@pytest.fixture
def site(tmp_path, monkeypatch):
    """The launcher pointed at a copy of the data folder, a fake RunPod and a fake pod."""
    data = _copy_data(tmp_path)
    clock, runpod = Clock(), FakeRunPod()
    pod = FakePod(runpod)
    monkeypatch.setattr(launcher, "DATA", data)
    monkeypatch.setattr(launcher, "sleep", clock.sleep)
    monkeypatch.setattr(launcher, "monotonic", clock.monotonic)
    monkeypatch.setattr(launcher, "ssh", pod)
    monkeypatch.setattr(launcher, "Api", lambda key: runpod)
    monkeypatch.setattr(launcher, "api_key", lambda: "not-a-real-key")
    monkeypatch.setattr(launcher.signal, "signal", lambda *args: None)
    yield SimpleNamespace(data=data, clock=clock, runpod=runpod, pod=pod)
    assert runpod.unexpected == []


def _records(folder: Path) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted(folder.glob("*.pod.json"))]


def _run_folders(site) -> list[Path]:
    runs = site.data / "runs"
    return [path for path in runs.iterdir() if path.is_dir()] if runs.exists() else []


# --------------------------------------------------------------------------- what is asked for


def _modal_assignment(name: str):
    tree = ast.parse(MODAL_SOURCE)
    return next(node.value for node in tree.body if isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name)


def _modal_pins(name: str) -> list[str]:
    return next([arg.value for arg in call.args] for call in ast.walk(_modal_assignment(name))
                if isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "pip_install")


def test_jobs_follow_the_modal_launchers_schedule():
    assert launcher.SCHEDULE == ast.literal_eval(_modal_assignment("SCHEDULE"))
    jobs = launcher.plan_jobs(PLAN, list(PLAN["devices"]), list(PLAN["workloads"]), 0, "", "T")
    assert len(jobs) == 20
    schedule = {}
    for device, workload, order, placement, name in jobs:
        schedule.setdefault((device, workload), []).append((order, placement))
        assert name.startswith(device.lower())
    assert schedule[("H100", "llama31_70b")] == [("up", "low"), ("down", "high"), ("down", "low"), ("up", "high")]
    assert schedule[("A100", "llama2_13b")] == [("up", "low"), ("down", "high")]


def test_jobs_equal_the_modal_launchers_jobs():
    pytest.importorskip("modal")
    sys.path.insert(0, str(SCRIPTS))
    modal_launcher = _load("modal_tp_decode")
    for repeats, label in ((0, ""), (1, "pilot"), (3, "")):
        ours = launcher.plan_jobs(PLAN, list(PLAN["devices"]), list(PLAN["workloads"]), repeats, label, "T")
        assert ours == modal_launcher.plan_jobs(PLAN, list(PLAN["devices"]), list(PLAN["workloads"]), repeats,
                                                label, "T")


def test_only_keeps_a_repeats_order_and_placement():
    (job,) = launcher.plan_jobs(PLAN, ["H100"], ["llama31_70b"], 0, "", "T", only=(3,))
    assert job == ("H100", "llama31_70b", "down", "low", "h100-llama31-70b-T-3")


def test_the_primary_cell_runs_first_and_the_rest_keep_plan_order():
    declared = launcher.plan_jobs(PLAN, list(PLAN["devices"]), list(PLAN["workloads"]), 0, "", "T")
    ordered = launcher.launch_order(PLAN, declared)
    primary = (PLAN["primary_cell"]["device"], PLAN["primary_cell"]["workload"])
    assert [job[:2] for job in ordered[:4]] == [primary] * 4
    assert ordered[4:] == [job for job in declared if job[:2] != primary]


def test_a_pod_asks_for_the_gpus_the_plan_names():
    for key, device in PLAN["devices"].items():
        body = launcher.pod_body(PLAN, key, "x", 250, [], rehearse=False)
        assert body["gpu"] == {"id": device["expected_name"], "count": 8}
        assert (body["cloud"], body["ports"], body["startSsh"]) == ("SECURE", ["22/tcp"], True)
        assert body["name"] == "tp-decode-x" and "dataCenterIds" not in body
    body = launcher.pod_body(PLAN, "H100", "x", 250, ["US-TX-4"], rehearse=True)
    assert body["gpu"]["count"] == 1 and body["dataCenterIds"] == ["US-TX-4"]


def test_the_pod_environment_has_the_versions_the_modal_launcher_pins():
    wanted = launcher.read_requirements(DATA / launcher.REQUIREMENTS)
    for pin in _modal_pins("image"):
        name, version = pin.split("==")
        assert wanted[re.sub(r"[-_.]+", "-", name).lower()] == version
    assert list(launcher.FETCH_PINS) == _modal_pins("fetch_image")
    lines = [line for line in (DATA / launcher.REQUIREMENTS).read_text().splitlines() if not line.startswith("#")]
    assert len(lines) == len(wanted) == 122
    assert all(re.fullmatch(r"[a-z0-9-]+==[A-Za-z0-9.+]+", line) for line in lines)  # exact pins, nothing else


def test_the_environment_must_equal_the_requirements():
    wanted = {"torch": "2.5.1", "vllm": "0.6.4.post1"}
    assert launcher.environment_problems(wanted, dict(wanted)) == []
    assert launcher.environment_problems(wanted, {"torch": "2.6.0", "extra": "1.0"}) == [
        "torch 2.6.0 is installed, 2.5.1 is required", "vllm is missing", "extra 1.0 is not in the requirements"]


def test_shards_are_checked_against_the_plans_hashes(tmp_path):
    shards = {"a.safetensors": b"a", "b.safetensors": b"b"}
    for name, data in shards.items():
        (tmp_path / name).write_bytes(data)
    wanted = {name: hashlib.sha256(data).hexdigest() for name, data in shards.items()}
    assert launcher.verify_shards(tmp_path, wanted) == 2
    with pytest.raises(SystemExit, match="b.safetensors"):
        launcher.verify_shards(tmp_path, {**wanted, "b.safetensors": "0" * 64})
    with pytest.raises(FileNotFoundError):
        launcher.verify_shards(tmp_path, {**wanted, "c.safetensors": "0" * 64})


def test_the_runner_gets_the_arguments_the_modal_launcher_passes():
    command = launcher.harness_command("py", "plan.json", "H100", "llama31_70b", "up", "low", Path("/o"), Path("/p"))
    assert command == ["py", "/root/tp-decode/measure_tp_decode.py", "--plan", "/root/tp-decode/plan.json",
                       "--device", "H100", "--workload", "llama31_70b", "--out", "/o", "--profile-dir", "/p",
                       "--order", "up", "--placement", "low"]
    modal_command = MODAL_SOURCE[MODAL_SOURCE.index("command = ["):MODAL_SOURCE.index("offline =")]
    assert [arg for arg in command if arg.startswith("--")] == re.findall(r'"(--[a-z-]+)"', modal_command)


def test_the_runner_is_offline_and_reads_the_weights_where_the_download_put_them(tmp_path, monkeypatch):
    modal_offline = MODAL_SOURCE[MODAL_SOURCE.index("offline ="):MODAL_SOURCE.index("code = subprocess.run")]
    runner = launcher.runner_env(tmp_path)
    assert {key: runner[key] for key in re.findall(r'"([A-Z_]+)": "1"', modal_offline)} == {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    download = launcher.fetch_env(tmp_path)
    assert download["HF_HOME"] == runner["HF_HOME"] == f"{tmp_path}/huggingface"
    assert "HF_HUB_OFFLINE" not in download and download["HF_HUB_ENABLE_HF_TRANSFER"] == "1"
    ran = []
    monkeypatch.setattr(launcher, "_run", lambda argv, env=None: ran.append((argv, env)))
    launcher.ensure_weights(tmp_path, "uv", "plan.json", "llama31_8b")
    assert ran[1][0][-2:] == list(launcher.FETCH_PINS)  # the downloader's own pins, apart from the runner's
    assert ran[2][0][2:] == ["pod-fetch", "--plan", "/root/tp-decode/plan.json", "--workload", "llama31_8b"]
    assert ran[2][1]["HF_HOME"] == runner["HF_HOME"]


def test_the_api_key_comes_from_the_environment_or_from_runpodctls_config(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        launcher.api_key()
    (tmp_path / ".runpod").mkdir()
    (tmp_path / ".runpod" / "config.toml").write_text("apiurl = 'https://example.invalid'\napikey = 'from-config'\n")
    assert launcher.api_key() == "from-config"
    monkeypatch.setenv("RUNPOD_API_KEY", "from-env")
    assert launcher.api_key() == "from-env"


def test_api_calls_send_the_key_and_decode_every_kind_of_answer():
    seen = []
    answers = {"/v2/pods": (201, b'{"id": "p1"}'), "/v2/pods/p1": (204, b""),
               "/v2/pods/none": (404, b'{"error": "nope"}'), "/v2/odd": (502, b"<html>bad gateway</html>")}

    class Handler(http.server.BaseHTTPRequestHandler):
        def answer(self):
            sent = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append((self.command, self.path, self.headers.get("Authorization"), sent))
            status, body = answers[self.path]
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = do_DELETE = answer

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        api = launcher.Api("the-key", f"http://127.0.0.1:{server.server_port}/v2")
        assert api.call("POST", "/pods", {"name": "x"}) == (201, {"id": "p1"})
        assert api.call("DELETE", "/pods/p1") == (204, None)
        assert api.call("GET", "/pods/none") == (404, {"error": "nope"})
        assert api.call("GET", "/odd") == (502, "<html>bad gateway</html>")
    finally:
        server.shutdown()
        server.server_close()
    assert seen[0] == ("POST", "/v2/pods", "Bearer the-key", b'{"name": "x"}')
    assert [call[0] for call in seen] == ["POST", "DELETE", "GET", "GET"]


def test_an_unreachable_runpod_is_an_answer_and_never_an_exception():
    api = launcher.Api("the-key")
    assert api.base == "http://127.0.0.1:9/v2"  # the closed port these tests point the launcher at
    status, detail = launcher.ask(api, "GET", "/pods")
    assert status == 0 and isinstance(detail, str)
    assert launcher.pod_state(api, "p1") is None and launcher.stock(api, "NVIDIA H200", 8)["known"] is False


# --------------------------------------------------------------------------- nothing without --spend


def test_run_without_spend_creates_nothing(site, capsys):
    assert launcher.main(["run", *ONE]) == 0
    assert site.runpod.calls == [] and site.pod.commands == []
    assert "Nothing was created" in capsys.readouterr().out


def test_plan_shows_stock_and_a_cost_bound_and_creates_nothing(site, capsys):
    site.runpod.balance = 4.75
    assert launcher.main(["plan", *ONE]) == 0
    out = capsys.readouterr().out
    assert "H200 llama31_8b order=up placement=low" in out
    assert "8 x NVIDIA H200 is $35.12 per pod-hour on Secure Cloud. In stock: US-TX-4 (medium)." in out
    assert "Cost bound: $193.16 if every pod ran its whole 330-minute limit" in out  # 35.12 * (20 + 300 + 10) / 60
    assert "Account balance: $4.75 (prepaid)." in out
    assert {call[0] for call in site.runpod.calls} == {"GET"} and site.pod.commands == []
    site.runpod.stock = "NONE"
    launcher.main(["plan", *ONE])
    assert "In stock: none right now." in capsys.readouterr().out


def test_the_whole_plan_is_twenty_pods_with_the_primary_cell_first(site, capsys):
    assert launcher.main(["plan"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if "order=" in line]
    assert len(lines) == 20 and all("H100 llama31_70b" in line for line in lines[:4])


def test_no_pod_is_created_when_the_balance_does_not_cover_its_time_limit(site, capsys):
    site.runpod.balance = 150.0
    assert launcher.main(["run", "--spend", *ONE]) == 1
    assert site.runpod.made("POST") == [] and site.pod.commands == []
    assert "the balance of $150.00 does not cover this pod's 330-minute limit ($193.16)" in capsys.readouterr().out
    assert launcher.main(["run", "--spend", *ONE, "--max-minutes", "200"]) == 0  # 35.12 * 230 / 60 = $134.63
    assert len(site.runpod.made("POST")) == 1


def test_no_pod_is_created_when_the_account_has_no_ssh_key(site):
    site.runpod.keys = []
    with pytest.raises(SystemExit, match="No SSH key is registered"):
        launcher.main(["run", "--spend", *ONE])
    assert site.runpod.made("POST") == []


# --------------------------------------------------------------------------- one pod, start to end


def test_a_run_ends_with_its_files_here_and_the_pod_deleted(site):
    assert launcher.main(["run", "--spend", *ONE]) == 0
    (run_dir,) = _run_folders(site)
    # Only the runner's files are in the run folder, because the analysis rejects a folder with anything else.
    assert sorted(path.name for path in run_dir.iterdir()) == ["manifest.json", "trials.jsonl"]
    (record,) = _records(site.data / "runs")
    assert (record["run"], record["exit_code"], record["deleted"]) == (run_dir.name, 0, True)
    assert record["request"]["gpu"] == {"id": "NVIDIA H200", "count": 8}
    assert (record["data_center"], record["cost_per_hour"]) == ("US-TX-4", 35.12)
    assert record["pod_side"] == site.pod.pod_side and "error" not in record
    raw = site.data / "raw" / run_dir.name
    assert sorted(path.name for path in raw.iterdir()) == ["guard.log", "launcher.log", "pod-side.json",
                                                           "profiles.tar"]
    assert record["fetched"]["problems"] == [] and site.runpod.pods == {}
    assert len(site.runpod.made("POST")) == len(site.runpod.made("DELETE")) == 1


def test_the_pod_gets_the_runner_and_one_detached_command(site):
    launcher.main(["run", "--spend", *ONE])
    assert set(site.pod.uploaded) == {*launcher.HARNESS, *launcher.PLANS, launcher.REQUIREMENTS,
                                      "runpod_tp_decode.py"}
    assert all(member.uid == 0 for member, _data in site.pod.uploaded.values())
    (record,) = _records(site.data / "runs")
    assert record["files_sha256"] == {name: hashlib.sha256(data).hexdigest()
                                      for name, (_member, data) in site.pod.uploaded.items()}
    assert site.pod.uploaded["plan.json"][1] == (DATA / "plan.json").read_bytes()
    (started,) = site.pod.sent(START)
    assert started.startswith("mkdir -p /root/tp-decode-work || exit 1; rm -f /root/tp-decode-work/")
    assert "; nohup python3 /root/tp-decode/runpod_tp_decode.py pod-run --device H200 --workload llama31_8b " in started
    assert "--order up --placement low --plan-name plan.json" in started
    assert "--guard-minutes 315 --idle-minutes 30 > " in started  # 300 to run, 10 to copy, and a margin
    assert "--smoke" not in started and started.endswith(f"&& echo {launcher.STARTED}")


def test_every_pod_of_a_launch_gets_the_files_as_they_were_at_its_start(site, monkeypatch):
    read, real = [], launcher.pod_files
    monkeypatch.setattr(launcher, "pod_files", lambda: read.append(1) or real())
    assert launcher.main(["run", "--spend", *TWO]) == 0
    assert len(read) == 1 and len(site.pod.sent(UPLOAD)) == 2
    first, second = _records(site.data / "runs")
    assert first["files_sha256"] == second["files_sha256"]


@pytest.mark.parametrize("shell", [name for name in ("bash", "sh") if shutil.which(name)])
def test_the_start_command_returns_at_once_and_says_whether_the_run_is_alive(tmp_path, monkeypatch, shell):
    """Through a real shell and a pipe, as sshd runs it: the command must not wait for the run it started.

    The pod's shell is bash, which keeps a pipe open for a backgrounded ``a && b`` list. dash does not.
    """
    remote, work = tmp_path / "remote", tmp_path / "work"
    remote.mkdir()
    monkeypatch.setattr(launcher, "REMOTE", str(remote))
    monkeypatch.setattr(launcher, "WORK", str(work))
    pid_file = work / "r1.pid"
    # A stand-in for the pod-side run: with --smoke it lives for 8 seconds, without it names a process that is gone.
    (remote / "runpod_tp_decode.py").write_text(
        "import os, sys, time\n"
        "alive = sys.argv[-1] == '--smoke'\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid() if alive else 999999999) + chr(10))\n"
        "time.sleep(8 * alive)\n")
    job = ("H200", "llama31_8b", "up", "low", "r1")
    began = time.monotonic()
    result = subprocess.run([shell, "-c", launcher.start_command(job, "plan.json", 315, 30, True)],
                            capture_output=True, timeout=60)
    took = time.monotonic() - began
    os.kill(int(pid_file.read_text()), signal.SIGKILL)
    assert launcher.STARTED in result.stdout.decode() and took < 6, (took, result)
    assert (work / "r1.log").exists()
    result = subprocess.run([shell, "-c", launcher.start_command(job, "plan.json", 315, 30, False)],
                            capture_output=True, timeout=60)
    assert launcher.STARTED not in result.stdout.decode() and result.returncode != 0


def test_the_commands_sent_to_the_pod_are_ones_the_pod_side_parser_takes(tmp_path, monkeypatch):
    seen = {}
    for name in ("pod_run", "pod_guard", "pod_smoke"):
        monkeypatch.setattr(launcher, name, lambda args, name=name: seen.update({name: args}) or 0)
    monkeypatch.setattr(launcher.os, "_exit", lambda code: None)
    job = ("H200", "llama31_8b", "up", "low", "r1")
    started = launcher.start_command(job, "plan.json", 315, 30, True)
    words = shlex.split(started[started.index("nohup "):started.index(" > ")])
    assert words[:3] == ["nohup", "python3", "/root/tp-decode/runpod_tp_decode.py"]
    assert launcher.main(words[3:]) == 0
    assert vars(seen["pod_run"]) == {
        "command": "pod-run", "device": "H200", "workload": "llama31_8b", "order": "up", "placement": "low",
        "plan_name": "plan.json", "run_name": "r1", "guard_minutes": 315.0, "idle_minutes": 30.0, "smoke": True}
    spawned = []
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda argv, **kwargs: spawned.append(argv))
    monkeypatch.setattr(launcher.subprocess, "run", lambda argv, **kwargs: spawned.append(argv))
    launcher.start_guard(tmp_path, 315.0, 30.0, tmp_path / "r1.exit_code")
    launcher.run_smoke(Path("python"), tmp_path, "plan.json", "llama31_8b")
    for argv in spawned:
        assert argv[1].endswith("runpod_tp_decode.py") and launcher.main(argv[2:]) == 0
    assert (seen["pod_guard"].minutes, seen["pod_guard"].idle_minutes, seen["pod_guard"].once) == (315.0, 30.0, False)
    assert seen["pod_guard"].marker == str(tmp_path / "r1.exit_code")
    assert seen["pod_smoke"].out == str(tmp_path / "smoke.json")
    launcher.main(["pod-guard", "--minutes", "0", "--once"])  # what a rehearsal sends
    assert seen["pod_guard"].once is True


def test_the_poll_command_tells_finished_alive_and_dead_apart(tmp_path, monkeypatch):
    """Through a real shell: what the launcher reads every 30 seconds while a pod measures."""
    monkeypatch.setattr(launcher, "WORK", str(tmp_path))
    (tmp_path / "results").mkdir()

    def poll() -> str:
        return subprocess.run(["sh", "-c", launcher.poll_command("r1")], capture_output=True, timeout=60).stdout.decode()

    assert poll() == "tp-decode-dead\n"  # nothing was ever started
    (tmp_path / "r1.pid").write_text(f"{os.getpid()}\n")
    assert poll() == "tp-decode-alive\n"
    (tmp_path / "r1.log").write_text("first line\nDownloading the weights\n")
    assert poll() == "tp-decode-alive\nDownloading the weights\n"
    (tmp_path / "r1.pid").write_text("999999999\n")
    assert poll() == "tp-decode-dead\n"
    (tmp_path / "results" / "r1.exit_code").write_text("70\n")
    assert poll() == "tp-decode-exit=70\n"


@pytest.mark.parametrize("broken", [UPLOAD, START, POLL])
def test_the_pod_is_deleted_wherever_the_run_breaks(site, broken):
    site.pod.fail = broken
    assert launcher.main(["run", "--spend", *TWO, "--max-minutes", "5"]) == 1
    assert site.pod.sent(broken), "the step that was broken must have been reached"
    assert site.runpod.pods == {} and len(site.runpod.made("POST")) == len(site.runpod.made("DELETE")) == 1
    (record,) = _records(site.data / "runs")
    assert record["deleted"] is True and record["error"]
    assert _run_folders(site) == []
    if broken != UPLOAD:  # the pod's log has the reason, so it is kept
        assert (site.data / "raw" / record["run"] / "launcher.log").exists()


def test_a_finished_run_whose_files_cannot_be_copied_keeps_its_pod(site, capsys):
    """Deleting that pod would lose a run that cost hours. The launcher stops and says how to collect it."""
    site.pod.fail = COPY
    assert launcher.main(["run", "--spend", *TWO]) == 1
    out = capsys.readouterr().out
    assert "finished (runner exit code 0)" not in out and "Stopping with 1 pod(s) not started." in out
    (record,) = _records(site.data / "runs")
    assert record["exit_code"] == 0 and "could not copy the run's files from the pod" in record["error"]
    assert len(site.pod.sent(COPY)) > 20 and site.clock.now >= 10 * 60  # it kept trying for --fetch-minutes
    assert list(site.runpod.pods) == [record["pod_id"]] and site.runpod.made("DELETE") == []
    assert (record["deleted"], record["left_for_collect"]) == (False, True)
    assert f"POD {record['pod_id']} WAS LEFT RUNNING" in out
    assert f"collect {record['pod_id']} {record['run']}" in out
    # Once the connection is back, collect copies the files and deletes the pod.
    site.pod.fail, site.pod.polls_before_done = None, 0
    assert launcher.main(["collect", record["pod_id"], record["run"]]) == 0
    assert [path.name for path in _run_folders(site)] == [record["run"]] and site.runpod.pods == {}


def test_a_failed_run_whose_files_cannot_be_copied_does_not_keep_its_pod(site):
    site.pod.fail, site.pod.exit_code = COPY, 2
    assert launcher.main(["run", "--spend", *ONE]) == 1
    assert site.runpod.pods == {} and _records(site.data / "runs")[0]["deleted"] is True


def test_an_interrupt_during_the_copy_deletes_the_pod(site, monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(launcher, "fetch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        launcher.main(["run", "--spend", *ONE])
    assert site.runpod.pods == {} and _records(site.data / "runs")[0]["deleted"] is True


def test_a_run_without_its_traces_is_finished_and_the_launcher_stops_to_say_so(site, capsys):
    site.pod.no_traces = True
    assert launcher.main(["run", "--spend", *TWO]) == 1
    out = capsys.readouterr().out
    assert "finished (runner exit code 0)" in out
    assert "The run's own files are complete, but the raw profiler traces were not copied." in out
    assert len(_run_folders(site)) == 1 and len(site.runpod.made("POST")) == 1 and site.runpod.pods == {}


def test_a_copy_that_does_not_match_the_manifest_is_not_accepted(site):
    trials = b'{"trial": 1}\n'
    site.pod.run_files = {"manifest.json": json.dumps({"trials_sha256": hashlib.sha256(trials).hexdigest()}).encode(),
                          "trials.jsonl": trials}
    assert launcher.main(["run", "--spend", *ONE]) == 0
    site.pod.run_files["trials.jsonl"] = trials[:-3]  # cut short on the way
    assert launcher.main(["run", "--spend", *ONE, "--label", "again"]) == 1
    assert len(_run_folders(site)) == 1
    record = next(record for record in _records(site.data / "runs") if "error" in record)
    assert "does not match the SHA-256 in the manifest" in record["error"] and record["left_for_collect"] is True


def test_the_exit_code_is_read_past_other_output(site):
    site.pod.noise = b"Welcome to the pod\n\n"
    assert launcher.main(["run", "--spend", *ONE]) == 0
    assert launcher.wait_done(site.runpod, "p", TARGET, "r", 1) == (0, "")


def test_a_run_that_died_on_the_pod_is_not_waited_for(site):
    site.pod.dead = True
    assert launcher.main(["run", "--spend", *ONE]) == 1
    assert site.clock.now < 60 and site.runpod.pods == {}
    (record,) = _records(site.data / "runs")
    assert record["exit_code"] is None and record["error"] == "the run on the pod ended without an exit code"
    raw = site.data / "raw" / record["run"]
    assert (raw / "launcher.log").read_bytes() == b"log line\n"  # the log is kept, for the reason
    assert (raw / "partial" / "manifest.json").exists() and _run_folders(site) == []


def test_the_pod_is_deleted_when_ssh_never_comes_up(site):
    site.runpod.ssh_ready = False
    assert launcher.main(["run", "--spend", *ONE]) == 1
    assert site.runpod.pods == {} and site.pod.commands == []
    assert 20 * 60 <= site.clock.now < 21 * 60
    assert "did not answer SSH within 20 minutes" in _records(site.data / "runs")[0]["error"]


def test_a_refused_ssh_key_ends_the_wait_within_a_minute(site):
    site.pod.refuse_key = True
    assert launcher.main(["run", "--spend", *ONE]) == 1
    assert site.runpod.pods == {} and site.clock.now <= 60
    assert "refused the SSH key" in _records(site.data / "runs")[0]["error"]


def test_the_pod_is_deleted_when_the_launcher_is_interrupted(site, monkeypatch):
    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(launcher, "wait_done", interrupt)
    with pytest.raises(KeyboardInterrupt):
        launcher.main(["run", "--spend", *ONE])
    assert site.runpod.pods == {}
    assert _records(site.data / "runs")[0]["deleted"] is True


def test_a_run_past_its_time_limit_is_deleted_and_its_partial_files_are_kept_apart(site):
    site.pod.polls_before_done = 10**6
    assert launcher.main(["run", "--spend", *ONE, "--max-minutes", "30"]) == 1
    (record,) = _records(site.data / "runs")
    assert record["exit_code"] is None and record["deleted"] is True
    assert record["error"] == "the run was not finished after 30 minutes"
    assert _run_folders(site) == [] and (site.data / "raw" / record["run"] / "partial" / "trials.jsonl").exists()
    assert site.clock.now == 30 * 60


# --------------------------------------------------------------------------- when to stop


def test_the_launcher_stops_at_the_first_run_that_does_not_finish_cleanly(site, capsys):
    site.pod.exit_code = 2
    assert launcher.main(["run", "--spend", *TWO]) == 1
    assert len(site.runpod.made("POST")) == 1 and site.runpod.pods == {}
    assert "runner exit code 2" in capsys.readouterr().out


def test_two_clean_runs_use_two_pods_one_after_another(site):
    site.pod.polls_before_done = 0
    assert launcher.main(["run", "--spend", *TWO]) == 0
    assert len(site.runpod.made("POST")) == len(site.runpod.made("DELETE")) == 2
    posts = [index for index, call in enumerate(site.runpod.calls) if call[0] == "POST"]
    deletes = [index for index, call in enumerate(site.runpod.calls) if call[0] == "DELETE"]
    assert posts[0] < deletes[0] < posts[1] < deletes[1]


def test_no_pod_is_created_when_runpod_refuses_or_has_no_stock(site, capsys):
    site.runpod.create_status = 409
    assert launcher.main(["run", "--spend", *ONE]) == 1
    assert "RunPod did not create the pod (409)" in capsys.readouterr().out
    assert site.runpod.made("DELETE") == [] and site.pod.commands == []
    assert ("GET", "/pods", None) not in site.runpod.calls  # a clear no leaves nothing to look for
    site.runpod.stock, before = "NONE", site.clock.now
    assert launcher.main(["run", "--spend", *ONE, "--wait-minutes", "4"]) == 1
    assert len(site.runpod.made("POST")) == 1  # still only the refused request
    assert site.clock.now - before == 240
    assert "has no pod with 8 x NVIDIA H200 in stock" in capsys.readouterr().out


def test_a_lost_answer_to_pod_creation_does_not_leave_a_pod(site, capsys):
    answer = site.runpod.call

    def lossy(method, path, body=None):
        result = answer(method, path, body)
        if (method, path) == ("POST", "/pods"):
            raise TimeoutError("no answer")
        return result

    site.runpod.call = lossy
    assert launcher.main(["run", "--spend", *ONE]) == 1
    assert site.runpod.pods == {} and len(site.runpod.made("DELETE")) == 1
    assert "no answer from RunPod when creating the pod" in capsys.readouterr().out


def test_an_error_answer_to_pod_creation_does_not_leave_a_pod(site):
    site.runpod.create_status = 504  # the fake makes the pod all the same, as a gateway timeout can
    assert launcher.main(["run", "--spend", *ONE]) == 1
    assert site.runpod.pods == {} and len(site.runpod.made("DELETE")) == 1
    (record,) = _records(site.data / "runs")
    assert record["pod_id"] is None and len(record["found_by_name"]) == 1 and record["deleted"] is True


def test_an_unclear_create_answer_with_no_pod_listed_is_not_called_deleted(site, capsys):
    site.runpod.call = lambda method, path, body=None, answer=site.runpod.call: (
        (504, "<html>gateway timeout</html>") if (method, path) == ("POST", "/pods") else answer(method, path, body))
    assert launcher.main(["run", "--spend", *TWO]) == 1
    (record,) = _records(site.data / "runs")
    assert record["found_by_name"] == [] and record["deleted"] is False
    out = capsys.readouterr().out
    assert "no pod named tp-decode-h200-llama31-8b-" in out and "One may still appear" in out
    assert site.clock.now >= 60  # it looked for a minute


def test_unreadable_ssh_keys_are_said_and_do_not_stop_the_launch(site, capsys):
    site.runpod.call = lambda method, path, body=None, answer=site.runpod.call: (
        (403, {"error": "forbidden"}) if path == "/account/ssh-keys" else answer(method, path, body))
    assert launcher.main(["run", "--spend", *ONE]) == 0
    assert "SSH keys could not be read (RunPod answered 403)" in capsys.readouterr().out


def test_an_interrupt_while_the_pod_is_being_created_does_not_leave_a_pod(site):
    site.runpod.interrupt_create = True
    with pytest.raises(KeyboardInterrupt):
        launcher.main(["run", "--spend", *ONE])
    assert site.runpod.pods == {} and len(site.runpod.made("DELETE")) == 1
    assert _records(site.data / "runs")[0]["deleted"] is True


def test_a_pod_that_cannot_be_deleted_is_reported_and_stops_the_launcher(site, capsys):
    site.runpod.delete_status = 500
    assert launcher.main(["run", "--spend", *TWO]) == 1
    assert len(site.runpod.made("POST")) == 1 and len(site.runpod.made("DELETE")) == 20
    assert site.clock.now >= 4 * 60  # it kept trying for minutes, because nothing else may stop this pod soon
    assert _records(site.data / "runs")[0]["deleted"] is False
    assert "MAY STILL BE RUNNING" in capsys.readouterr().out


def test_delete_counts_a_pod_that_is_already_gone_and_survives_a_dead_network(site):
    assert launcher.delete_pod(site.runpod, "never-existed") is True

    def offline(method, path, body=None):
        raise OSError("network is unreachable")

    site.runpod.call = offline
    assert launcher.delete_pod(site.runpod, "pod1") is False
    site.runpod.call = lambda method, path, body=None: (200, "<html>sign in to the hotel wifi</html>")
    assert launcher.delete_pod(site.runpod, "pod1") is False  # a page that is no answer from RunPod


def _signalled_launcher(tmp_path, ignore_hangup: bool):
    """Start the launcher in its own process with a fake RunPod whose pod never answers SSH."""
    data = _copy_data(tmp_path)
    calls = tmp_path / "calls.txt"
    child = tmp_path / "child.py"
    child.write_text(f"""
import importlib.util, signal, sys, time
if {ignore_hangup!r}:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)  # what nohup does
spec = importlib.util.spec_from_file_location("runpod_tp_decode", {str(SCRIPTS / "runpod_tp_decode.py")!r})
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class Fake:
    pods = {{}}

    def call(self, method, path, body=None):
        with open({str(calls)!r}, "a") as handle:
            handle.write(method + " " + path + chr(10))
        if (method, path) == ("POST", "/pods"):
            self.pods["p1"] = body
            return 201, {{"id": "p1", "name": body["name"]}}
        if method == "DELETE":
            time.sleep(1.0)  # slow, so that later signals arrive during the delete
            self.pods.pop("p1", None)
            return 204, None
        if path.startswith("/catalog"):
            return 200, {{"availability": "HIGH", "price": {{"secure": 1.0}}, "maxCount": {{"secure": 8}}}}
        if path == "/billing/balance":
            return 200, {{"balanceAmount": 1e6, "billingMode": "PREPAID"}}
        if path == "/account/ssh-keys":
            return 200, {{"keys": ["ssh-ed25519 AAAA test"]}}
        if path == "/pods/p1" and "p1" in self.pods:
            return 200, {{"id": "p1", "status": "RUNNING", "ssh": {{"direct": None}}}}
        return 404, None


launcher.DATA = __import__("pathlib").Path({str(data)!r})
launcher.Api, launcher.api_key, launcher.keep_awake = (lambda key: Fake()), (lambda: "k"), (lambda: None)
raise SystemExit(launcher.main(["run", "--spend", "--devices", "H200", "--workloads", "llama31_8b", "--only", "1"]))
""")
    process = subprocess.Popen([sys.executable, str(child)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for _ in range(200):  # until the pod exists and the launcher waits for its SSH
        if calls.exists() and "GET /pods/p1" in calls.read_text():
            break
        time.sleep(0.05)
    return process, calls, data


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="needs POSIX signals")
def test_a_closed_terminal_still_deletes_the_pod(tmp_path):
    """Real signals: a closing terminal can send SIGHUP twice, and more signals may come during the delete."""
    process, calls, data = _signalled_launcher(tmp_path, ignore_hangup=False)
    try:
        process.send_signal(signal.SIGHUP)
        time.sleep(0.002)
        process.send_signal(signal.SIGHUP)
        time.sleep(0.4)
        process.send_signal(signal.SIGINT)
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=30)
    finally:
        process.kill()
    assert "DELETE /pods/p1" in calls.read_text()
    (record,) = _records(data / "runs")
    assert record["deleted"] is True and process.returncode not in (0, None)


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="needs POSIX signals")
def test_a_launch_under_nohup_goes_on_when_its_terminal_closes(tmp_path):
    process, calls, data = _signalled_launcher(tmp_path, ignore_hangup=True)
    try:
        process.send_signal(signal.SIGHUP)
        time.sleep(0.5)
        assert process.poll() is None and "DELETE" not in calls.read_text()
        process.send_signal(signal.SIGTERM)  # and a real stop still deletes the pod
        process.communicate(timeout=30)
    finally:
        process.kill()
    assert "DELETE /pods/p1" in calls.read_text() and _records(data / "runs")[0]["deleted"] is True


# --------------------------------------------------------------------------- fetch, collect, sweep, rehearse


def test_fetch_writes_only_the_runs_own_files(site, tmp_path):
    site.pod.unsafe = True
    fetched = launcher.fetch(TARGET, "r1", tmp_path / "out" / "r1", tmp_path / "raw", 10)
    assert fetched["run_files"] == ["manifest.json", "trials.jsonl"] and fetched["problems"] == []
    assert sorted(path.name for path in (tmp_path / "out" / "r1").iterdir()) == ["manifest.json", "trials.jsonl"]
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["r1"]
    assert not (tmp_path / "escape.txt").exists()


def test_fetch_makes_no_run_folder_for_a_pod_that_never_reached_the_runner(site, tmp_path):
    site.pod.run_files = {}
    fetched = launcher.fetch(TARGET, "r1", tmp_path / "r1", tmp_path / "raw", 10)
    assert fetched["run_files"] == [] and not (tmp_path / "r1").exists()
    assert (tmp_path / "raw" / "pod-side.json").exists()


def test_collect_fetches_a_finished_run_and_deletes_the_pod(site):
    site.runpod.pods["pod9"] = {"id": "pod9", "name": "tp-decode-x", "status": "RUNNING", "dataCenterId": "US-TX-4",
                                "ssh": {"direct": {"host": "h", "port": 1, "username": "root"}}}
    site.pod.polls_before_done = 0
    assert launcher.main(["collect", "pod9", "h200-llama31-8b-T-1"]) == 0
    assert (site.data / "runs" / "h200-llama31-8b-T-1" / "manifest.json").exists()
    assert site.runpod.pods == {}
    record = json.loads((site.data / "runs" / "h200-llama31-8b-T-1.collect.json").read_text())
    assert (record["pod_id"], record["exit_code"], record["deleted"]) == ("pod9", 0, True)


def test_collect_leaves_the_pod_alone_when_the_copy_fails(site, capsys):
    site.runpod.pods["pod9"] = {"id": "pod9", "name": "tp-decode-x", "status": "RUNNING",
                                "ssh": {"direct": {"host": "h", "port": 1, "username": "root"}}}
    site.pod.polls_before_done, site.pod.fail = 0, COPY
    assert launcher.main(["collect", "pod9", "h200-llama31-8b-T-1"]) == 1
    assert "pod9" in site.runpod.pods and "The pod was left as it is." in capsys.readouterr().out


def test_collect_leaves_an_unfinished_pod_alone(site):
    site.runpod.pods["pod9"] = {"id": "pod9", "name": "tp-decode-x", "status": "RUNNING",
                                "ssh": {"direct": {"host": "h", "port": 1, "username": "root"}}}
    site.pod.polls_before_done = 10**6
    assert launcher.main(["collect", "pod9", "h200-llama31-8b-T-1"]) == 1
    assert "pod9" in site.runpod.pods and site.runpod.made("DELETE") == []


def test_sweep_touches_only_this_launchers_pods(site, capsys):
    site.runpod.pods = {"a": {"id": "a", "name": "someone-elses-pod", "status": "EXITED"},
                        "b": {"id": "b", "name": "tp-decode-h100-llama31-70b-T-1", "status": "RUNNING", "cost": 35.12}}
    assert launcher.main(["sweep"]) == 1
    assert site.runpod.made("DELETE") == []
    out = capsys.readouterr().out
    assert "tp-decode-h100-llama31-70b-T-1" in out and "someone-elses-pod" not in out
    assert launcher.main(["sweep", "--delete"]) == 0
    assert list(site.runpod.pods) == ["a"]


def test_a_rehearsal_uses_one_gpu_and_shows_what_the_pod_can_do(site, capsys):
    site.pod.exit_code = 1  # the runner needs all 8 GPUs and stops at once on one
    site.pod.pod_side["smoke"] = {"vLLM generates on one GPU": {"ok": True, "detail": "8 tokens"}}
    assert launcher.main(REHEARSE) == 0
    (record,) = _records(site.data / "rehearsal-runs")
    assert record["request"]["gpu"] == {"id": "NVIDIA A100-SXM4-80GB", "count": 1}
    assert record["run"].startswith("rehearsal-a100-") and record["self_delete"]["worked"] is True
    assert not (site.data / "runs").exists()
    (started,) = site.pod.sent(START)
    assert "--guard-minutes 60 --idle-minutes 30 --smoke > " in started  # 45 to run, 10 to copy, and a margin
    assert site.pod.sent("pod-guard") == ["python3 /root/tp-decode/runpod_tp_decode.py pod-guard --minutes 0 --once"]
    out = capsys.readouterr().out
    assert "ok: the pod deleted itself when asked" in out and "ok: vLLM generates on one GPU (8 tokens)" in out
    assert "the pod sees 64 CPUs, 1000 GiB of memory, 500 GiB of /dev/shm and unknown of free disk" in out


def test_a_rehearsal_keeps_the_reason_when_the_pod_cannot_delete_itself(site, capsys):
    site.pod.exit_code, site.pod.self_delete = 1, False
    site.pod.pod_side["smoke"] = {"vLLM generates on one GPU": {"ok": True, "detail": "8 tokens"}}
    assert launcher.main(REHEARSE) == 1
    (record,) = _records(site.data / "rehearsal-runs")
    assert record["self_delete"] == {"worked": False, "said": "asked RunPod to delete pod: HTTP 403"}
    assert record["deleted"] is True and site.runpod.pods == {}  # the launcher deleted it from outside
    assert "NO: the pod deleted itself when asked" in capsys.readouterr().out


def test_a_rehearsal_fails_when_a_step_or_a_check_failed(site, capsys):
    site.pod.exit_code, site.pod.pod_side = 64, {"seconds": {}, "error": "environment: differs"}
    assert launcher.main(REHEARSE) == 1
    out = capsys.readouterr().out
    assert "NO: the environment was built and equals the requirements" in out
    assert "NO: the one-GPU checks ran" in out and site.runpod.pods == {}
    site.pod.exit_code = 1
    site.pod.pod_side = {"seconds": {"environment": 1, "weights": 1, "measurement": 1},
                         "smoke": {"vLLM generates on one GPU": {"ok": False, "detail": "RuntimeError('no CUDA')"}}}
    assert launcher.main([*REHEARSE, "--label", "second"]) == 1
    assert "NO: vLLM generates on one GPU (RuntimeError('no CUDA'))" in capsys.readouterr().out


# --------------------------------------------------------------------------- on the pod


@pytest.fixture
def on_pod(tmp_path, monkeypatch):
    """pod_run with its work folder here and the installs replaced by stubs."""
    work = tmp_path / "work"
    work.mkdir()
    state = SimpleNamespace(work=work, guards=[], fail=None, guard_alive=True,
                            runner=[sys.executable, "-c", "raise SystemExit(0)"])

    def environment(work_dir, uv, record):
        if state.fail == "environment":
            raise SystemExit("the environment differs from the requirements: torch is missing")
        return Path(sys.executable)

    def weights(work_dir, uv, plan_name, workload):
        if state.fail == "weights":
            raise subprocess.CalledProcessError(1, ["pod-fetch"])

    def guard(work_dir, minutes, idle_minutes, marker):
        state.guards.append((minutes, idle_minutes, marker.name))
        return SimpleNamespace(poll=lambda: None if state.guard_alive else 1)

    monkeypatch.setattr(launcher, "WORK", str(work))
    monkeypatch.setattr(launcher, "sleep", lambda seconds: None)
    monkeypatch.setattr(launcher.os, "setsid", lambda: None)
    monkeypatch.setattr(launcher, "start_guard", guard)
    monkeypatch.setattr(launcher, "pinned_uv", lambda work_dir: "uv")
    monkeypatch.setattr(launcher, "ensure_environment", environment)
    monkeypatch.setattr(launcher, "ensure_weights", weights)
    monkeypatch.setattr(launcher, "harness_command", lambda *args: state.runner)
    return state


POD_ARGS = argparse.Namespace(device="H100", workload="llama31_8b", order="up", placement="low",
                              plan_name="plan.json", run_name="r1", guard_minutes=315.0, idle_minutes=30.0,
                              smoke=False)


@pytest.mark.parametrize("fail, runner_code, expected, steps", [
    (None, 0, 0, ["environment", "weights", "measurement"]),
    (None, 2, 2, ["environment", "weights", "measurement"]),
    ("environment", 0, 64, []),
    ("weights", 0, 65, ["environment"]),
])
def test_the_pod_always_leaves_an_exit_code(on_pod, fail, runner_code, expected, steps):
    on_pod.fail = fail
    on_pod.runner = [sys.executable, "-c", f"raise SystemExit({runner_code})"]
    assert launcher.pod_run(POD_ARGS) == expected
    results = on_pod.work / "results"
    assert (results / "r1.exit_code").read_text() == f"{expected}\n"
    record = json.loads((results / "r1.pod-side.json").read_text())
    assert record["exit_code"] == expected and list(record["seconds"]) == steps
    assert ("error" in record) == (fail is not None) and "smoke" not in record
    assert (results / "r1").is_dir() and on_pod.guards == [(315.0, 30.0, "r1.exit_code")]
    assert (on_pod.work / "r1.pid").read_text() == f"{os.getpid()}\n"
    assert record["host"]["cpu_count"] > 0 and set(record["host"]) == {
        "cpu_count", "dev_shm_bytes", "disk_free_bytes", "memory_bytes", "cgroup_cpu_max", "cgroup_memory_max",
        "gpus"}


def test_the_pod_leaves_an_exit_code_when_the_runner_cannot_start(on_pod):
    on_pod.runner = [str(on_pod.work / "no-such-python")]
    assert launcher.pod_run(POD_ARGS) == 70
    assert (on_pod.work / "results" / "r1.exit_code").read_text() == "70\n"


def test_a_guard_of_zero_minutes_starts_no_guard(on_pod):
    on_pod.guard_alive = False  # would stop the run if a guard were started
    args = argparse.Namespace(**{**vars(POD_ARGS), "guard_minutes": 0.0, "idle_minutes": 0.0})
    assert launcher.pod_run(args) == 0
    assert on_pod.guards == [] and (on_pod.work / "results" / "r1.exit_code").read_text() == "0\n"


def test_the_pod_does_not_count_as_started_without_its_guard(on_pod):
    on_pod.guard_alive = False
    with pytest.raises(SystemExit, match="guard"):
        launcher.pod_run(POD_ARGS)
    assert not (on_pod.work / "r1.pid").exists() and not (on_pod.work / "results" / "r1.exit_code").exists()


def test_the_runner_on_the_pod_gets_the_offline_environment(on_pod):
    seen = on_pod.work / "env.json"
    on_pod.runner = [sys.executable, "-c", "import json, os, sys; json.dump({k: os.environ.get(k) for k in "
                     "('HF_HOME', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}, open(sys.argv[1], 'w'))", str(seen)]
    assert launcher.pod_run(POD_ARGS) == 0
    assert json.loads(seen.read_text()) == {"HF_HOME": f"{on_pod.work}/huggingface", "HF_HUB_OFFLINE": "1",
                                            "TRANSFORMERS_OFFLINE": "1"}


def test_a_rehearsal_pod_records_its_one_gpu_checks(on_pod, monkeypatch):
    asked = []
    monkeypatch.setattr(launcher, "run_smoke", lambda *args: asked.append(args[2:]) or {"a check": {"ok": True}})
    assert launcher.pod_run(argparse.Namespace(**{**vars(POD_ARGS), "smoke": True})) == 0
    record = json.loads((on_pod.work / "results" / "r1.pod-side.json").read_text())
    assert record["smoke"] == {"a check": {"ok": True}} and asked == [("plan.json", "llama31_8b")]


def test_the_one_gpu_checks_report_each_check_by_itself(tmp_path, monkeypatch):
    state = SimpleNamespace(cuda=True, engine=[])

    class LLM:
        def __init__(self, **settings):
            state.engine.append(settings)

        def generate(self, prompts, params):
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=list(range(params.max_tokens)))])]

    cuda = SimpleNamespace(is_available=lambda: state.cuda, get_device_name=lambda index: "NVIDIA A100-SXM4-80GB")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, __version__="2.5.1+cu124"))
    monkeypatch.setitem(sys.modules, "pynvml", SimpleNamespace(
        nvmlInit=lambda: None, nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetTotalEnergyConsumption=lambda handle: 123456))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=lambda repo, name, revision: f"/cache/{repo}/{revision}/{name}"))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(
        LLM=LLM, SamplingParams=lambda **settings: SimpleNamespace(**settings)))
    args = argparse.Namespace(plan=str(DATA / "plan.json"), workload="llama31_8b", out=str(tmp_path / "smoke.json"))
    assert launcher.pod_smoke(args) == 0
    checks = json.loads((tmp_path / "smoke.json").read_text())
    assert list(checks) == ["torch sees the GPU", "NVML reads the board's energy counter",
                            "the weights are found offline", "vLLM generates on one GPU"]
    assert all(check["ok"] for check in checks.values()) and checks["vLLM generates on one GPU"]["detail"] == "8 tokens"
    model = PLAN["workloads"]["llama31_8b"]
    assert state.engine[0]["model"] == model["hf_model"] and state.engine[0]["revision"] == model["hf_revision"]
    assert state.engine[0]["dtype"] == "float16" and state.engine[0]["tensor_parallel_size"] == 1
    state.cuda = False
    assert launcher.pod_smoke(args) == 1
    checks = json.loads((tmp_path / "smoke.json").read_text())
    assert [check["ok"] for check in checks.values()] == [False, True, True, True]


def _guard(monkeypatch, tmp_path, answers, marker_at=None):
    """Run pod_guard on a clock. Returns the times at which it asked RunPod to delete the pod."""
    clock, asked, marker = Clock(), [], tmp_path / "r1.exit_code"

    def sleep(seconds):
        clock.sleep(seconds)
        if marker_at is not None and clock.now >= marker_at:
            marker.write_text("0\n")

    def delete_self():
        asked.append(clock.now)
        return answers.pop(0)

    monkeypatch.setattr(launcher, "sleep", sleep)
    monkeypatch.setattr(launcher, "monotonic", clock.monotonic)
    monkeypatch.setattr(launcher, "delete_self", delete_self)
    args = argparse.Namespace(minutes=315.0, idle_minutes=30.0, marker=str(marker), once=False)
    assert launcher.pod_guard(args) == 0
    return asked


def test_the_guard_deletes_the_pod_at_the_time_limit_and_keeps_trying(monkeypatch, tmp_path):
    assert _guard(monkeypatch, tmp_path, [1, 1, 0]) == [315 * 60, 316 * 60, 317 * 60]


def test_the_guard_deletes_a_finished_pod_nobody_came_for(monkeypatch, tmp_path):
    (asked,) = _guard(monkeypatch, tmp_path, [0], marker_at=40 * 60)
    assert 70 * 60 <= asked <= 70 * 60 + 30  # half an hour after the run finished at minute 40


def test_a_rehearsals_guard_asks_once_and_returns_the_answer(monkeypatch):
    asked = []
    monkeypatch.setattr(launcher, "delete_self", lambda: asked.append(1) or 1)
    assert launcher.pod_guard(argparse.Namespace(minutes=0.0, idle_minutes=0.0, marker="", once=True)) == 1
    assert asked == [1]


def test_the_one_gpu_checks_survive_a_process_that_hangs_at_its_end(tmp_path, monkeypatch):
    written = ['{"torch sees the GPU": {"ok": true, "detail": "A100"}}']  # only the first process writes a result

    def hang(command, **kwargs):
        if written:
            (tmp_path / "smoke.json").write_text(written.pop())
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(launcher.subprocess, "run", hang)
    assert launcher.run_smoke(Path("python"), tmp_path, "plan.json", "llama31_8b") == {
        "torch sees the GPU": {"ok": True, "detail": "A100"}}
    (tmp_path / "smoke.json").unlink()
    result = launcher.run_smoke(Path("python"), tmp_path, "plan.json", "llama31_8b")["the one-GPU checks ran"]
    assert result["ok"] is False and "TimeoutExpired" in result["detail"]


def test_the_pod_deletes_itself_with_its_own_key(monkeypatch, capsys):
    seen, status, exits = [], [204], {"remove": 0}

    class PodApi:
        def __init__(self, key):
            seen.append(key)

        def call(self, method, path, body=None):
            seen.append((method, path))
            return status[0], None

    def runpodctl(argv, **kwargs):
        seen.append((argv, kwargs["env"]["RUNPOD_API_KEY"]))
        return subprocess.CompletedProcess(argv, exits.get(argv[1], 0), "", "")

    monkeypatch.setattr(launcher, "Api", PodApi)
    monkeypatch.setattr(launcher.subprocess, "run", runpodctl)
    monkeypatch.setenv("RUNPOD_POD_ID", "abc123")
    monkeypatch.setenv("RUNPOD_API_KEY", "pod-key")
    assert launcher.delete_self() == 0
    assert seen == ["pod-key", ("DELETE", "/pods/abc123")]
    # If the REST call is refused, the pod falls back to the image's own tool, in both of its spellings.
    seen.clear()
    status[0] = 403
    assert launcher.delete_self() == 0
    assert seen[2:] == [(["runpodctl", "remove", "pod", "abc123"], "pod-key")]
    seen.clear()
    exits["remove"] = 1
    assert launcher.delete_self() == 0
    assert [entry[0] for entry in seen[2:]] == [["runpodctl", "remove", "pod", "abc123"],
                                               ["runpodctl", "pod", "delete", "abc123"]]
    monkeypatch.delenv("RUNPOD_API_KEY")
    assert launcher.delete_self() == 1
    assert "cannot delete itself" in capsys.readouterr().out
