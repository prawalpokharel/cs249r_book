"""Tests for the Vast.ai launcher of the tensor-parallel decode test (paper/scripts/vast_tp_decode.py).

No instance is created and nothing leaves this machine. A fake Vast.ai API and a fake
ssh stand in for the real ones, so every path from creation to deletion runs here.
"""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

PAPER = Path(__file__).resolve().parents[1] / "paper"
SCRIPTS = PAPER / "scripts"
DATA = PAPER / "data" / "gpu-tp-decode"
MACHINE = 160176


def _load(name: str):
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vast = _load("vast_tp_decode")
pods = vast.pods
RUN = ["run", "--spend", "--machine-id", str(MACHINE), "--devices", "H100", "--workloads", "llama31_70b",
       "--only", "1"]


@pytest.fixture(autouse=True)
def no_real_vast(monkeypatch):
    """A test that forgets its fake reaches a closed local port, never Vast.ai."""
    monkeypatch.setattr(vast, "API", "http://127.0.0.1:9")
    monkeypatch.setattr(pods, "keep_awake", lambda: None)


class Clock:
    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def monotonic(self) -> float:
        return self.now


class FakeVast:
    """Answers the API calls the launcher makes and remembers them."""

    def __init__(self):
        self.calls, self.instances, self.unexpected = [], {}, []
        self.listed, self.credit, self.machine_of_new, self.create_status = True, 500.0, MACHINE, 200
        self.delete_status, self.status_msg = 200, ""

    def call(self, method: str, path: str, body: dict | None = None):
        if path.startswith("/api/v1/instances/?"):  # the listing, which only exists in version 1
            self.calls.append((method, "/api/v1/instances/", body))
            return 200, {"success": True, "instances": list(self.instances.values()), "next_token": None}
        assert path.startswith("/api/v0/"), path
        path = path[len("/api/v0"):]
        self.calls.append((method, path, body))
        if (method, path) == ("POST", "/bundles/"):
            count = body["num_gpus"]["eq"]
            found = {"id": 777, "machine_id": body["machine_id"]["eq"], "num_gpus": count, "gpu_name": "H100 SXM",
                     "dph_total": 27.4, "inet_down_cost": 0.0133, "geolocation": "Taiwan, TW",
                     "driver_version": "595.112.13", "cpu_name": "Xeon Platinum 8462Y+"}
            return 200, {"offers": [found] if self.listed else []}
        if (method, path) == ("GET", "/users/current"):
            return 200, {"credit": self.credit, "balance": 0.0}
        if (method, path) == ("PUT", "/asks/777/"):
            if 400 <= self.create_status < 500:
                return self.create_status, {"success": False, "error": "no_such_ask"}
            instance_id = 9000 + len(self.calls)
            self.instances[instance_id] = {
                "id": instance_id, "label": body["label"], "machine_id": self.machine_of_new,
                "actual_status": "running", "status_msg": self.status_msg, "public_ipaddr": "203.0.113.7\n",
                "ports": {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40022"}]}, "dph_total": 27.4,
                "geolocation": "Taiwan, TW", "ssh_host": "ssh5.vast.ai", "ssh_port": 31000, "keys": []}
            if self.create_status == 0:  # Vast.ai made the instance and its answer was lost
                return 0, "TimeoutError()"
            return 200, {"success": True, "new_contract": instance_id}
        if path.startswith("/instances/"):
            instance_id = int(path.split("/")[2].split("?")[0])
            row = self.instances.get(instance_id)
            if path.endswith("/ssh/") and method == "POST":
                if row is None:
                    return 404, {"success": False}
                row["keys"].append(body["ssh_key"])
                return 200, {"success": True}
            if method == "GET":
                return 200, {"instances": row}
            if row is None:
                return 404, {"success": False, "error": "not_found"}
            if method == "DELETE" and self.delete_status == 200:
                del self.instances[instance_id]
                return 200, {"success": True}
            if method == "DELETE":
                return self.delete_status, {"success": False, "error": "try later"}
            if method == "PUT" and body == {"state": "stopped"}:
                row["actual_status"] = "exited"
                return 200, {"success": True}
        self.unexpected.append((method, path))
        return 500, None

    def made(self, method: str, prefix: str = "") -> list:
        return [call for call in self.calls if call[0] == method and call[1].startswith(prefix)]


def _tar(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in files.items():
            member = tarfile.TarInfo(f"./{name}")
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return buffer.getvalue()


class FakeInstance:
    """Answers the ssh commands the launcher sends to an instance."""

    def __init__(self, api: FakeVast):
        self.api, self.commands, self.targets, self.uploaded = api, [], [], {}
        self.exit_code, self.polls_before_done, self.fail, self.self_delete = 0, 2, None, True
        self.run_files = {"manifest.json": b"{}", "trials.jsonl": b"{}\n"}
        self.pod_side = {"seconds": {"environment": 150.0, "weights": 40.0, "measurement": 2000.0},
                         "smoke": {"vLLM generates on one GPU": {"ok": True, "detail": "8 tokens"}},
                         "host": {"cpu_count": 96, "memory_bytes": 1500 * 2**30, "dev_shm_bytes": 700 * 2**30,
                                  "disk_free_bytes": 280 * 2**30}}

    def __call__(self, target, command, timeout=120, data=None, stdout=subprocess.PIPE):
        self.commands.append(command)
        self.targets.append(target)

        def answer(code=0, out=b"", err=b""):
            return subprocess.CompletedProcess(["ssh"], code, out, err)

        if self.fail and self.fail in command:
            return answer(255, err=b"connection lost")
        if command == "true":
            return answer()
        if data is not None:
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                self.uploaded = {member.name: tar.extractfile(member).read() for member in tar.getmembers()}
            return answer()
        if "pod-guard" in command and "--once" in command:
            if self.self_delete:
                self.api.instances.clear()
            return answer(out=b"asked Vast.ai to delete instance: HTTP 200")
        if "pod-guard" in command:
            return answer(out=f"{vast.GUARD_STARTED}\n".encode())
        if "pod-run" in command:
            return answer(out=f"{pods.STARTED}\n".encode())
        if "tp-decode-alive" in command:
            if self.polls_before_done > 0:
                self.polls_before_done -= 1
                return answer(out=b"tp-decode-alive\nDownloading the weights\n")
            return answer(out=f"tp-decode-exit={self.exit_code}\n".encode())
        if command.startswith("tar -C /root/tp-decode-work/results/"):
            return answer(out=_tar(self.run_files))
        if command.startswith("tar -C") and "/profiles" in command:
            stdout.write(_tar({"trace.json.gz": b"t"}))
            return answer()
        if command.startswith("cat ") and command.rstrip("'").endswith(".pod-side.json"):
            return answer(out=json.dumps(self.pod_side).encode())
        if command.startswith("cat ") and command.rstrip("'").endswith(".log"):
            return answer(out=b"log line\n")
        raise AssertionError(f"unexpected ssh command: {command}")

    def sent(self, marker: str) -> list[str]:
        return [command for command in self.commands if marker in command]


@pytest.fixture
def site(tmp_path, monkeypatch):
    """The launcher pointed at a copy of the data folder, a fake Vast.ai and a fake instance."""
    data = tmp_path / "gpu-tp-decode"
    data.mkdir()
    for name in (*pods.PLANS, pods.REQUIREMENTS):
        shutil.copy(DATA / name, data / name)
    key = tmp_path / "id_test"
    key.write_text("private\n")
    (tmp_path / "id_test.pub").write_text("ssh-ed25519 AAAA test@here\n")
    clock, api = Clock(), FakeVast()
    box = FakeInstance(api)
    monkeypatch.setattr(pods, "DATA", data)
    for module in (pods, vast):
        monkeypatch.setattr(module, "sleep", clock.sleep)
        monkeypatch.setattr(module, "monotonic", clock.monotonic)
    monkeypatch.setattr(pods, "ssh", box)
    monkeypatch.setattr(vast, "Api", lambda key: api)
    monkeypatch.setattr(vast, "api_key", lambda: "not-a-real-key")
    monkeypatch.setattr(pods.signal, "signal", lambda *args: None)
    yield SimpleNamespace(data=data, clock=clock, api=api, box=box, key=str(key))
    assert api.unexpected == []


def _main(site, *extra: str) -> int:
    return vast.main([*RUN, "--ssh-key", site.key, *extra])


def _records(folder: Path) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted(folder.glob("*.vast.json"))]


# --------------------------------------------------------------------------- a clean run


def test_a_clean_run_is_fetched_and_its_instance_deleted(site):
    assert _main(site) == 0
    (record,) = _records(site.data / "runs")
    run = site.data / "runs" / record["run"]
    assert (run / "trials.jsonl").read_bytes() == b"{}\n"
    assert record["platform"] == "Vast.ai" and record["machine_id"] == MACHINE and record["exit_code"] == 0
    assert record["deleted"] is True and site.api.instances == {}
    assert record["ssh"] == "direct" and record["offer"]["dph_total"] == 27.4
    assert pods.run_finished(record)
    # the order, placement and name of the RunPod launcher's first repeat
    assert record["run"].startswith("h100-llama31-70b-") and record["run"].endswith("-1")


def test_the_instance_gets_the_pods_request_and_the_public_key(site):
    assert _main(site) == 0
    (_method, _path, body), = site.api.made("PUT", "/asks/")
    assert body["image"] == pods.IMAGE and body["runtype"] == "ssh_direc ssh_proxy" and body["disk"] == 300
    assert body["label"].startswith(pods.PREFIX)
    (_method, _path, query), = site.api.made("POST", "/bundles/")
    assert query["machine_id"] == {"eq": MACHINE} and query["num_gpus"] == {"eq": 8}
    (_method, path, key_body), = site.api.made("POST", "/instances/")
    assert path.endswith("/ssh/") and key_body == {"ssh_key": "ssh-ed25519 AAAA test@here"}
    assert site.box.targets[0] == {"host": "203.0.113.7", "port": 40022, "user": "root", "key": site.key,
                                   "via": "direct"}


def test_the_upload_has_both_launchers_and_the_harness(site):
    assert _main(site) == 0
    names = set(site.box.uploaded)
    assert {"vast_tp_decode.py", "runpod_tp_decode.py", *pods.HARNESS, *pods.PLANS, pods.REQUIREMENTS} <= names
    assert site.box.uploaded["vast_tp_decode.py"] == (SCRIPTS / "vast_tp_decode.py").read_bytes()


def test_the_guard_starts_before_the_run_and_the_run_starts_no_guard_of_its_own(site):
    assert _main(site) == 0
    commands = site.box.commands
    guard = next(i for i, c in enumerate(commands) if "pod-guard" in c)
    run = next(i for i, c in enumerate(commands) if "pod-run" in c)
    assert guard < run
    assert "--minutes 165 --idle-minutes 30" in commands[guard]  # 150 + 10 + 5, and 10 + 20
    assert "--guard-minutes 0 --idle-minutes 0" in commands[run]
    assert commands[run].startswith("export PATH=/usr/local/bin:/root/.local/bin:")
    for command in (commands[guard], commands[run]):
        assert subprocess.run(["bash", "-n", "-c", command]).returncode == 0


# --------------------------------------------------------------------------- refusals before any instance


def test_no_instance_without_spend(site):
    assert vast.main(["run", "--machine-id", str(MACHINE), "--devices", "H100", "--ssh-key", site.key]) == 0
    assert site.api.calls == []


def test_machine_id_is_required(site):
    with pytest.raises(SystemExit, match="--machine-id"):
        vast.main(["run", "--spend", "--devices", "H100", "--ssh-key", site.key])


def test_too_little_credit_creates_nothing(site):
    site.api.credit = 50.0  # one instance's bound is 27.4 * 190 / 60 + 0.0133 * 200 = 89.42
    assert _main(site) == 1
    assert site.api.made("PUT", "/asks/") == []


def test_a_machine_without_an_offer_is_waited_for_and_then_given_up(site):
    site.api.listed = False
    assert _main(site, "--wait-minutes", "4") == 1
    assert len(site.api.made("POST", "/bundles/")) == 3
    assert site.api.made("PUT", "/asks/") == []


def test_a_refused_create_leaves_nothing_to_delete(site):
    site.api.create_status = 400
    assert _main(site) == 1
    (record,) = _records(site.data / "runs")
    assert record["deleted"] is True and site.api.made("DELETE") == []


# --------------------------------------------------------------------------- failures after creation


def test_an_instance_on_another_machine_is_deleted_before_the_upload(site):
    site.api.machine_of_new = 999
    assert _main(site) == 1
    (record,) = _records(site.data / "runs")
    assert "machine 999" in record["error"] and record["deleted"] is True
    assert site.box.uploaded == {} and site.api.instances == {}


def test_a_lost_create_answer_is_found_by_label_and_deleted(site):
    site.api.create_status = 0
    assert _main(site) == 1
    (record,) = _records(site.data / "runs")
    assert len(record["found_by_label"]) == 1 and record["deleted"] is True and site.api.instances == {}


def test_an_interrupt_deletes_the_instance(site, monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(vast, "wait_done", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _main(site)
    (record,) = _records(site.data / "runs")
    assert record["deleted"] is True and site.api.instances == {}


def test_a_failed_run_keeps_its_log_and_stops_the_launch(site):
    site.box.exit_code = 70
    assert vast.main([*RUN[:-2], "--ssh-key", site.key]) == 1  # four repeats asked for, one started
    (record,) = _records(site.data / "runs")
    assert record["exit_code"] == 70 and record["deleted"] is True
    assert len(site.api.made("PUT", "/asks/")) == 1


def test_a_clean_run_whose_files_cannot_be_copied_is_left_for_collect(site):
    site.box.fail = "tar -C /root/tp-decode-work/results/"
    assert _main(site) == 1
    (record,) = _records(site.data / "runs")
    assert record["left_for_collect"] is True and record["deleted"] is False
    assert len(site.api.instances) == 1 and site.api.made("DELETE") == []


def test_collect_fetches_and_deletes(site):
    site.box.fail = "tar -C /root/tp-decode-work/results/"
    _main(site)
    (instance_id,) = site.api.instances
    (record,) = _records(site.data / "runs")
    site.box.fail = None
    assert vast.main(["collect", str(instance_id), record["run"], "--ssh-key", site.key]) == 0
    assert (site.data / "runs" / record["run"] / "manifest.json").exists() and site.api.instances == {}


# --------------------------------------------------------------------------- rehearsal and sweep


def test_a_rehearsal_uses_one_gpu_and_checks_the_self_delete(site):
    site.api.machine_of_new = 5
    code = vast.main(["run", "--spend", "--rehearse", "--machine-id", "5", "--devices", "H100", "--workloads",
                      "llama31_8b", "--only", "1", "--ssh-key", site.key])
    assert code == 0
    (_method, _path, query), = site.api.made("POST", "/bundles/")
    assert query["num_gpus"] == {"eq": 1} and query["machine_id"] == {"eq": 5}
    (record,) = _records(site.data / "rehearsal-runs")
    assert record["self_delete"]["worked"] is True and record["deleted"] is True
    assert "--smoke" in site.box.sent("pod-run")[0]
    assert "--minutes 0 --once" in site.box.sent("--once")[0]


def test_sweep_lists_and_deletes_only_this_launchers_instances(site, capsys):
    site.api.instances = {1: {"id": 1, "label": "tp-decode-x", "actual_status": "running"},
                          2: {"id": 2, "label": "someone-else", "actual_status": "running"}}
    assert vast.main(["sweep"]) == 1
    assert "tp-decode-x" in capsys.readouterr().out and len(site.api.instances) == 2
    assert vast.main(["sweep", "--delete"]) == 0
    assert set(site.api.instances) == {2}


def test_plan_shows_the_offer_and_a_cost_bound(site, capsys):
    assert vast.main(["plan", "--machine-id", str(MACHINE), "--devices", "H100"]) == 0
    out = capsys.readouterr().out
    assert "8 instance(s)" in out  # 4 of 70B, 2 of 13B and 2 of 8B
    assert f"Cost bound: ${(27.4 * 190 / 60 + 0.0133 * 200) * 8:.2f}" in out
    assert "$27.40 per hour" in out and "Account credit: $500.00" in out
    assert site.api.made("PUT") == []


# --------------------------------------------------------------------------- on the instance


def test_ssh_target_falls_back_to_the_proxy():
    assert vast.ssh_target({"ssh_host": "ssh5.vast.ai", "ssh_port": 31000, "ports": {}}, "k") == {
        "host": "ssh5.vast.ai", "port": 31000, "user": "root", "key": "k", "via": "proxy"}
    assert vast.ssh_target({"ports": None}, "k") is None


def test_delete_self_uses_the_instance_key_and_stops_when_deleting_is_refused(monkeypatch):
    api = FakeVast()
    api.instances[42] = {"id": 42, "actual_status": "running"}
    api.delete_status = 403
    keys = []

    def make(key):
        keys.append(key)
        return api

    monkeypatch.setattr(vast, "Api", make)
    monkeypatch.setattr(vast, "container_env", lambda: {"CONTAINER_ID": "42", "CONTAINER_API_KEY": "instance-key"})
    assert vast.delete_self() == 0
    assert keys == ["instance-key"]
    assert [call[:2] for call in api.calls] == [("DELETE", "/instances/42/"), ("PUT", "/instances/42/")]
    assert api.instances[42]["actual_status"] == "exited"


def test_delete_self_without_the_container_variables_fails(monkeypatch):
    monkeypatch.setattr(vast, "container_env", lambda: {})
    assert vast.delete_self() == 1


def test_pod_guard_uses_the_runpod_timing_with_the_vast_delete(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(pods, "pod_guard", lambda args: seen.update(args=args, delete=pods.delete_self) or 0)
    monkeypatch.setattr(pods, "delete_self", pods.delete_self)  # restored after the test
    monkeypatch.setattr(vast.os, "setsid", lambda: None)
    pid = tmp_path / "work" / "guard.pid"
    assert vast.main(["pod-guard", "--minutes", "165", "--idle-minutes", "30", "--marker", "m",
                      "--pid-file", str(pid)]) == 0
    assert seen["delete"] is vast.delete_self and seen["args"].minutes == 165 and pid.read_text().strip()


def test_the_instance_side_needs_only_the_standard_library():
    tree = __import__("ast").parse((SCRIPTS / "vast_tp_decode.py").read_text())
    imported = {alias.name.split(".")[0] for node in __import__("ast").walk(tree)
                if isinstance(node, __import__("ast").Import) for alias in node.names}
    imported |= {node.module.split(".")[0] for node in __import__("ast").walk(tree)
                 if isinstance(node, __import__("ast").ImportFrom) and node.module}
    assert imported - set(sys.stdlib_module_names) == {"runpod_tp_decode"}
