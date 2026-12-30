"""Tests for launch_runpod.py. No network: the RunPod API and SSH are fakes."""

import io
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import pytest

KERNELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KERNELS))

import grid  # noqa: E402
import launch_runpod as lr  # noqa: E402
import launchlib  # noqa: E402

# The sessions planned before Modal was added, so these tests also cover Community Cloud.
SESSIONS = [("h100", "SECURE", 1), ("h200", "SECURE", 4), ("h200", "COMMUNITY", 1), ("b200", "SECURE", 4),
            ("b200", "COMMUNITY", 1), ("a100", "SECURE", 1), ("l4", "SECURE", 2), ("l4", "COMMUNITY", 1)]
PLAN = {**grid.load_plan(), "sessions": [{"device": d, "provider": "runpod", "cloud": c, "count": n}
                                         for d, c, n in SESSIONS]}
PRICES = {"NVIDIA H100 80GB HBM3": 4.39, "NVIDIA H200": 5.29, "NVIDIA B200": 8.99, "NVIDIA A100-SXM4-80GB": 2.19,
          "NVIDIA L4": 0.69}
SALT = "0123456789abcdef0123456789abcdef"


class FakeApi:
    """The REST routes the launcher uses, with pods kept in a dict."""

    def __init__(self, balance=500.0, create=None, keys=1):
        self.calls, self.pods, self.deleted = [], {}, []
        self.balance, self.create, self.keys = balance, create, keys

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        route, _, query = path.partition("?")
        if route.startswith("/catalog/gpus/"):
            gpu_id = urllib.parse.unquote(route.split("/")[3])
            cloud = urllib.parse.parse_qs(query)["cloud"][0]
            price = PRICES[gpu_id]
            return 200, {"id": gpu_id, "price": {"secure": price, "community": round(price * 0.7, 2)},
                         "availability": "HIGH", "dataCenters": [{"id": f"DC-{cloud}", "availability": "HIGH"}]}
        if route == "/billing/balance":
            return 200, {"balanceAmount": self.balance, "billingMode": "PREPAID"}
        if route == "/account/ssh-keys":
            return 200, {"keys": [{"name": "laptop"}] * self.keys}
        if method == "POST" and route == "/pods":
            if self.create:
                return self.create
            pod_id = f"pod{len(self.calls)}"
            self.pods[pod_id] = {"id": pod_id, "name": body["name"], "status": "RUNNING",
                                 "cost": PRICES[body["gpu"]["id"]], "dataCenterId": "US-KS-2", "cudaVersion": "13.2",
                                 "gpu": {"id": body["gpu"]["id"], "count": 1},
                                 "ssh": {"direct": {"host": "203.0.113.5", "port": 22022, "username": "root"}}}
            return 201, self.pods[pod_id]
        if method == "GET" and route == "/pods":
            return 200, {"pods": list(self.pods.values())}
        if route.startswith("/pods/"):
            pod_id = route.split("/")[2]
            if method == "DELETE":
                self.deleted.append(pod_id)
                self.pods.pop(pod_id, None)
                return 204, None
            return (200, self.pods[pod_id]) if pod_id in self.pods else (404, {"error": "not found"})
        return 404, None

    def posted(self):
        return [body for method, path, body in self.calls if method == "POST" and path == "/pods"]


def session_tar(device, passes, units, hashes=("hash-a",)):
    """A tar of the pod's results folder, as suite.run session writes it."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        def add(name, payload):
            data = json.dumps(payload).encode()
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))

        add("results/session.json", {"schema": "mlsysim-c-session/1", "device_key": device})
        for p in range(1, passes + 1):
            for i, unit in enumerate(["env", *units]):
                gpu_hash = hashes[min(i, len(hashes) - 1)]
                add(f"results/pass{p}/{i:02d}_{unit.replace(':', '__')}.json",
                    {"schema": "mlsysim-c-result/1", "unit": unit, "pass": p, "device_key": device, "ok": True,
                     "failures": [], "gpu_hash_start": gpu_hash, "gpu_hash_end": gpu_hash})
    return buffer.getvalue()


class FakePod:
    """Answers the launcher's SSH commands the way a healthy pod would."""

    def __init__(self, device, exit_code=0, hashes=("hash-a",), fail_fetch=False, interrupt_poll=False,
                 new_gpu_each_pod=False, live_gpu=None, live_polls=0):
        self.live_gpu, self.live_polls, self.polls = live_gpu, live_polls, 0
        self.device, self.exit_code, self.hashes, self.new_gpu = device, exit_code, hashes, new_gpu_each_pod
        self.fetches = 0
        self.fail_fetch, self.interrupt_poll = fail_fetch, interrupt_poll
        self.commands, self.inputs, self.uploaded = [], [], []

    def __call__(self, target, command, timeout=120, data=None, stdout=None):
        self.commands.append(command)
        self.inputs.append(data)

        def answer(code=0, out=b"", err=b""):
            return subprocess.CompletedProcess(["ssh"], code, out, err)

        if command == "true":
            return answer()
        if command.endswith("-xf -"):
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                self.uploaded = tar.getnames()
            return answer()
        if "read -r MLSYSIM_C_SALT" in command:
            return answer(out=b"mlsysim-c-run-started\n")
        if "mlsysim-c-exit=" in command:
            if self.interrupt_poll:
                raise KeyboardInterrupt
            self.polls += 1
            if self.polls <= self.live_polls:
                gpu = f"mlsysim-c-gpu={self.live_gpu}\n" if self.live_gpu else ""
                return answer(out=f"{gpu}mlsysim-c-alive\npass 1 of 3\n".encode())
            return answer(out=f"mlsysim-c-exit={self.exit_code}\n".encode())
        if command.endswith("-cf - results"):
            if self.fail_fetch:
                return answer(255, err=b"connection reset")
            self.fetches += 1
            hashes = (f"hash-{self.fetches}",) if self.new_gpu else self.hashes
            return answer(out=session_tar(self.device, PLAN["passes"], PLAN["units"], hashes))
        if command.startswith("cat "):
            return answer(out=b"a log line\n")
        raise AssertionError(f"unexpected command: {command}")


@pytest.fixture
def quiet(tmp_path, monkeypatch):
    """Runs and salt in tmp_path, no sleeping, no signal handlers, no caffeinate."""
    monkeypatch.setattr(launchlib, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(launchlib, "PILOT_DIR", tmp_path / "pilot-runs")
    monkeypatch.setattr(launchlib, "SALT_PATH", tmp_path / "salt")
    (tmp_path / "salt").write_text(SALT + "\n")
    monkeypatch.setattr(lr, "sleep", lambda _s: None)
    monkeypatch.setattr(lr, "keep_awake", lambda: None)
    monkeypatch.setattr(lr, "SIGNALS", ())
    monkeypatch.setattr(grid, "load_plan", lambda *_a: PLAN)
    return tmp_path


def one_record(base):
    runs = [p for p in base.iterdir() if p.is_dir()]
    assert len(runs) == 1
    return runs[0], launchlib.read_record(runs[0])


def job(device="h200", cloud="SECURE", smoke=False, passes=0):
    jobs = lr.plan_jobs(PLAN, False, [device], cloud, smoke, passes, base=Path("/nonexistent"))
    return jobs[0]


def test_pod_body_uses_plan_image_cloud_and_gpu_without_salt():
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    for device, cloud in (("h200", "COMMUNITY"), ("b200", "SECURE"), ("l4", "SECURE")):
        body = lr.pod_body(PLAN, job(device, cloud), "runpod-x-1", 80, [], "12.9", now=now)
        assert body["image"] == PLAN["container"]["base_image"]
        assert body["cloud"] == cloud
        assert body["gpu"] == {"id": PLAN["devices"][device]["names"][0], "count": 1, "minCudaVersion": "12.9"}
        assert body["ports"] == ["22/tcp"] and body["startSsh"] is True
        assert body["restarts"] == {"policy": "NEVER", "terminateOnExit": True}
        assert body["entrypoint"] == ["/bin/bash", "-c"] and body["cmd"] == [lr.START_SCRIPT.read_text()]
        assert body["name"].startswith(lr.PREFIX)
        assert body["stopAt"] == "2026-12-20T14:10:00Z"
        assert body["env"]["MLSYSIM_C_END_EPOCH"] == str(int(datetime(2026, 12, 20, 14, 0,
                                                                       tzinfo=timezone.utc).timestamp()))
        assert "dataCenterIds" not in body
        assert not any("SALT" in key for key in body["env"])
        assert "SALT" not in json.dumps(body)


def test_gpu_ids_are_the_plan_nvml_names():
    assert job("h100")["gpu_id"] == "NVIDIA H100 80GB HBM3"
    assert job("a100")["gpu_id"] == "NVIDIA A100-SXM4-80GB"
    assert job("b200")["gpu_id"] == "NVIDIA B200"


def test_jobs_run_b200_first_and_l4_last(tmp_path):
    jobs = lr.plan_jobs(PLAN, False, [], "", False, 0, base=tmp_path)
    need = launchlib.sessions_needed(PLAN, "runpod", tmp_path)
    assert len(jobs) == sum(n["to_run"] for n in need) > 0
    assert jobs[0]["device"] == "b200" and jobs[-1]["device"] == "l4"
    ranks = [lr.order_key(j) for j in jobs]
    assert ranks == sorted(ranks)
    assert {j["cloud"] for j in jobs} <= {"SECURE", "COMMUNITY"}
    assert not any(j["pilot"] for j in jobs)


def test_smoke_and_short_runs_never_go_to_runs():
    assert job(smoke=True)["pilot"] and job(smoke=True)["limit_minutes"] == lr.SMOKE_LIMIT_MINUTES
    trials = lr.plan_jobs(PLAN, False, ["h200", "b200"], "", True, 0, base=Path("/nonexistent"))
    assert [(j["device"], j["cloud"]) for j in trials] == [("b200", "SECURE"), ("b200", "COMMUNITY"),
                                                          ("h200", "SECURE"), ("h200", "COMMUNITY")]
    assert job(passes=1)["pilot"]
    assert not job(passes=PLAN["passes"])["pilot"]
    pilot = lr.plan_jobs(PLAN, True, [], "", False, 0)
    assert [(j["device"], j["smoke"]) for j in pilot] == [("b200", True), ("l4", False)]
    assert all(j["pilot"] for j in pilot)


def test_expected_hours_follow_the_plan_budget():
    assert lr.expected_hours(job(), PLAN) == pytest.approx(1.25)
    assert lr.expected_hours(job(passes=1), PLAN) == pytest.approx(0.25 + 1 / 3)
    assert lr.expected_hours(job(smoke=True), PLAN) == pytest.approx(0.25)


def test_unknown_device_is_refused():
    with pytest.raises(SystemExit):
        lr.plan_jobs(PLAN, False, ["tpu"], "", False, 0)


def test_funds_check_covers_the_whole_cap():
    found = {"known": True, "per_gpu_hour": 8.99}
    cap = lr.cap_minutes(job("b200"))
    assert cap == lr.LIMIT_MINUTES + lr.STOP_AT_MARGIN_MINUTES
    assert "does not cover" in lr.funds_problem(FakeApi(balance=19.0), found, cap)
    assert lr.funds_problem(FakeApi(balance=19.5), found, cap) == ""
    assert "price" in lr.funds_problem(FakeApi(), {"known": False}, cap)


def test_run_refuses_when_the_balance_is_short(quiet):
    api = FakeApi(balance=10.0)
    assert lr.cmd_run(lr.parse(["run", "--spend", "--devices", "b200", "--cloud", "SECURE"]), api) == 1
    assert api.posted() == []
    assert not (quiet / "runs").exists() or not any((quiet / "runs").iterdir())


def test_out_of_stock_pod_is_skipped_and_the_rest_run(quiet, monkeypatch, capsys):
    api, pod = FakeApi(), FakePod("l4", new_gpu_each_pod=True)
    real_call = api.call

    def call(method, path, body=None):  # Community Cloud has no stock
        status, answer = real_call(method, path, body)
        if path.startswith("/catalog/gpus/") and "cloud=COMMUNITY" in path:
            answer = dict(answer, availability="NONE", dataCenters=[])
        return status, answer

    api.call = call
    monkeypatch.setattr(lr, "ssh", pod)
    assert lr.cmd_run(lr.parse(["run", "--spend", "--devices", "l4"]), api) == 1
    records = [launchlib.read_record(p) for p in (quiet / "runs").iterdir()]
    assert [(r["cloud"], r["status"]) for r in records] == [("SECURE", "counted"), ("SECURE", "counted")]
    assert all(r["deleted"] for r in records) and api.pods == {}
    assert "1 pod(s) were skipped for lack of stock" in capsys.readouterr().out


def test_run_without_spend_creates_nothing(quiet):
    api = FakeApi()
    assert lr.cmd_run(lr.parse(["run", "--devices", "a100"]), api) == 0
    assert api.calls == []


def test_run_without_ssh_keys_stops_before_any_pod(quiet):
    api = FakeApi(keys=0)
    with pytest.raises(SystemExit):
        lr.cmd_run(lr.parse(["run", "--spend", "--devices", "a100"]), api)
    assert api.posted() == []


def test_full_session_is_counted_recorded_and_deleted(quiet, monkeypatch):
    api, pod = FakeApi(), FakePod("a100")
    monkeypatch.setattr(lr, "ssh", pod)
    assert lr.cmd_run(lr.parse(["run", "--spend", "--devices", "a100"]), api) == 0
    run_dir, record = one_record(quiet / "runs")
    assert record["status"] == "counted", record
    assert record["gpu_hash"] == "hash-a"
    for key in ("provider", "device", "cloud", "gpu_type", "data_center", "price_per_hour_at_launch", "pod_id",
                "start_utc", "end_utc", "billed_estimate_usd", "status"):
        assert record.get(key) is not None, key
    assert (record["provider"], record["device"], record["cloud"]) == ("runpod", "a100", "SECURE")
    assert record["gpu_type"] == "NVIDIA A100-SXM4-80GB" and record["price_per_hour_at_launch"] == 2.19
    assert record["deleted"] is True and api.deleted == [record["pod_id"]] and api.pods == {}
    assert len(launchlib.result_files(run_dir)) == PLAN["passes"] * (len(PLAN["units"]) + 1)
    assert (run_dir / "pod" / "run.log").exists()
    for name in ("grid.py", "plan.json", "suite/run.py", "container/setup.sh", "container/pod-run.sh",
                 "container/requirements.lock"):
        assert name in pod.uploaded


def test_salt_reaches_the_pod_only_on_stdin(quiet, monkeypatch):
    api, pod = FakeApi(), FakePod("a100")
    monkeypatch.setattr(lr, "ssh", pod)
    lr.cmd_run(lr.parse(["run", "--spend", "--devices", "a100"]), api)
    assert not any(SALT in command for command in pod.commands)
    assert not any(SALT in json.dumps(body) for _m, _p, body in api.calls)
    start = [i for i, c in enumerate(pod.commands) if "read -r MLSYSIM_C_SALT" in c]
    assert len(start) == 1 and pod.inputs[start[0]] == (SALT + "\n").encode()
    assert sum(1 for data in pod.inputs if data and SALT.encode() in data) == 1
    _run_dir, record = one_record(quiet / "runs")
    assert SALT not in json.dumps(record)


def test_start_command_runs_the_session_detached():
    command = lr.start_command(job("l4", smoke=True))
    assert command.startswith("IFS= read -r MLSYSIM_C_SALT")
    assert "nohup setsid sh /opt/mlsysim-c/kernels/container/pod-run.sh l4 --smoke" in command
    assert lr.session_options(job(passes=1)) == ["--passes", "1"]


def test_interrupt_deletes_the_pod_and_writes_the_record(quiet, monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(lr, "ssh", FakePod("a100", interrupt_poll=True))
    with pytest.raises(KeyboardInterrupt):
        lr.cmd_run(lr.parse(["run", "--spend", "--devices", "a100"]), api)
    _run_dir, record = one_record(quiet / "runs")
    assert api.pods == {} and api.deleted == [record["pod_id"]]
    assert record["status"] == "failed" and record["reason"] == "the launcher was interrupted"


def test_failed_session_is_fetched_judged_and_deleted(quiet, monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(lr, "ssh", FakePod("a100", exit_code=1))
    assert lr.cmd_run(lr.parse(["run", "--spend", "--devices", "a100"]), api) == 1
    _run_dir, record = one_record(quiet / "runs")
    assert record["status"] == "voided" and "code 1" in record["reason"]
    assert api.pods == {}


def test_failed_setup_is_reported_and_the_pod_deleted(quiet, monkeypatch):
    api = FakeApi()
    pod = FakePod("a100", exit_code=lr.FAILED_SETUP, fail_fetch=True)
    monkeypatch.setattr(lr, "ssh", pod)
    assert lr.cmd_run(lr.parse(["run", "--spend", "--devices", "a100"]), api) == 1
    _run_dir, record = one_record(quiet / "runs")
    assert record["status"] == "failed" and "setup.sh failed" in record["reason"]
    assert api.pods == {} and sum(c.endswith("-cf - results") for c in pod.commands) == 1


def test_two_gpus_in_one_session_void_it(quiet, monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(lr, "ssh", FakePod("a100", hashes=("hash-a", "hash-b")))
    assert lr.cmd_run(lr.parse(["run", "--spend", "--devices", "a100"]), api) == 1
    _run_dir, record = one_record(quiet / "runs")
    assert record["status"] == "voided" and "2 GPU hashes" in record["reason"]


def earlier_session(base, device, gpu_hash, status="counted"):
    run_dir = base / f"runpod-{device}-earlier-1"
    run_dir.mkdir(parents=True)
    launchlib.write_record(run_dir, {"provider": "runpod", "device": device, "cloud": "SECURE", "status": status,
                                     "gpu_hash": gpu_hash})
    return run_dir


def test_a_gpu_already_measured_ends_the_session_at_its_first_result(quiet, monkeypatch):
    earlier = earlier_session(launchlib.RUNS_DIR, "b200", "abc123")
    api, pod = FakeApi(), FakePod("b200", live_gpu="abc123", live_polls=1000)
    monkeypatch.setattr(lr, "ssh", pod)
    assert lr.cmd_run(lr.parse(["run", "--spend", "--devices", "b200", "--cloud", "SECURE"]), api) == 1
    assert pod.polls == 1 and len(api.posted()) == 1 and not api.pods
    record = next(r for path, r in launchlib.records(launchlib.RUNS_DIR) if path != earlier)
    assert record["status"] == "repeat" and record["reason"] == f"same GPU as {earlier.name}"
    assert record["stopped_early"] is True and record["gpu_hash"] == "abc123" and record["deleted"] is True
    need = {(n["device"], n["cloud"]): n["to_run"] for n in launchlib.sessions_needed(PLAN, "runpod",
                                                                                     launchlib.RUNS_DIR)}
    assert need[("b200", "SECURE")] == 3


@pytest.mark.parametrize(("device", "status", "gpu_hash"), [
    ("b200", "counted", "def456"), ("b200", "voided", "abc123"), ("h200", "counted", "abc123")])
def test_only_a_counted_gpu_of_the_same_device_ends_a_session(quiet, monkeypatch, device, status, gpu_hash):
    earlier = earlier_session(launchlib.RUNS_DIR, device, gpu_hash, status)
    pod = FakePod("b200", hashes=("abc123",), live_gpu="abc123", live_polls=2)
    monkeypatch.setattr(lr, "ssh", pod)
    monkeypatch.setattr(lr, "plan_jobs", lambda *_a, _job=job("b200"), **_k: [_job])
    assert lr.cmd_run(lr.parse(["run", "--spend", "--devices", "b200"]), FakeApi()) == 0
    record = next(r for path, r in launchlib.records(launchlib.RUNS_DIR) if path != earlier)
    assert pod.polls == 3 and record["status"] == "counted" and "stopped_early" not in record


def test_a_pilot_ignores_gpus_already_measured(quiet, monkeypatch):
    earlier_session(launchlib.RUNS_DIR, "b200", "abc123")
    pod = FakePod("b200", hashes=("abc123",), live_gpu="abc123", live_polls=2)
    monkeypatch.setattr(lr, "ssh", pod)
    lr.cmd_run(lr.parse(["run", "--spend", "--smoke", "--devices", "b200", "--cloud", "SECURE"]), FakeApi())
    assert pod.polls == 3 and "stopped_early" not in one_record(launchlib.PILOT_DIR)[1]


def test_poll_reports_the_gpu_of_a_live_run(tmp_path, monkeypatch):
    work = tmp_path / "a work folder"
    (work / "results" / "pass1").mkdir(parents=True)
    monkeypatch.setattr(lr, "WORK", str(work))
    (work / "run.pid").write_text(f"{os.getpid()}\n")
    (work / "run.log").write_text("pass 1\n")

    def poll():
        return subprocess.run(["sh", "-c", lr.poll_command()], capture_output=True, text=True).stdout.splitlines()

    assert poll() == ["mlsysim-c-alive", "pass 1"]
    env = work / "results" / "pass1" / "00_env.json"
    env.write_text('{"unit":"env","gpu_hash_start":"7cf6ff')  # a file still being written
    assert poll() == ["mlsysim-c-alive", "pass 1"]
    for text in ('{"unit":"env","gpu_hash_start":"7cf6ff63315a77b4","gpu":{}}',
                 json.dumps({"unit": "env", "gpu_hash_start": "7cf6ff63315a77b4"}, indent=1)):
        env.write_text(text)
        assert poll() == ["mlsysim-c-gpu=7cf6ff63315a77b4", "mlsysim-c-alive", "pass 1"]


def test_lost_copy_leaves_the_pod_for_collect(quiet, monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(lr, "ssh", FakePod("a100", fail_fetch=True))
    assert lr.cmd_run(lr.parse(["run", "--spend", "--devices", "a100", "--fetch-minutes", "0"]), api) == 1
    run_dir, record = one_record(quiet / "runs")
    assert record["left_for_collect"] is True and record["deleted"] is False
    assert api.deleted == [] and list(api.pods) == [record["pod_id"]]
    monkeypatch.setattr(lr, "ssh", FakePod("a100"))
    assert lr.cmd_collect(lr.parse(["collect", record["pod_id"], run_dir.name]), api) == 0
    record = launchlib.read_record(run_dir)
    assert record["status"] == "counted" and record["deleted"] is True and api.pods == {}


def test_no_answer_to_create_finds_and_deletes_the_pod_by_name(quiet, monkeypatch):
    api = FakeApi(create=(0, "timed out"))
    monkeypatch.setattr(lr, "ssh", FakePod("a100"))
    real_call = api.call

    def call(method, path, body=None):  # the pod exists although the answer was lost
        status, answer = real_call(method, path, body)
        if method == "POST" and path == "/pods":
            api.pods["ghost"] = {"id": "ghost", "name": body["name"], "status": "RUNNING"}
        return status, answer

    api.call = call
    assert lr.cmd_run(lr.parse(["run", "--spend", "--devices", "a100"]), api) == 1
    _run_dir, record = one_record(quiet / "runs")
    assert record["found_by_name"] == ["ghost"] and record["deleted"] is True and api.deleted == ["ghost"]


def test_refused_create_stops_without_a_pod(quiet, monkeypatch):
    api = FakeApi(create=(400, {"error": "no capacity"}))
    monkeypatch.setattr(lr, "ssh", FakePod("a100"))
    assert lr.cmd_run(lr.parse(["run", "--spend", "--devices", "a100"]), api) == 1
    _run_dir, record = one_record(quiet / "runs")
    assert record["status"] == "failed" and record["pod_id"] is None
    assert not any(method == "GET" and path == "/pods" for method, path, _b in api.calls)


def test_pilot_smoke_goes_to_pilot_runs(quiet, monkeypatch):
    api, pod = FakeApi(), FakePod("b200")
    monkeypatch.setattr(lr, "ssh", pod)
    lr.cmd_run(lr.parse(["run", "--spend", "--devices", "b200", "--cloud", "SECURE", "--smoke"]), api)
    assert not (quiet / "runs").exists()
    _run_dir, record = one_record(quiet / "pilot-runs")
    assert record["pilot"] is True and record["smoke"] is True and record["limit_minutes"] == lr.SMOKE_LIMIT_MINUTES
    assert any("pod-run.sh b200 --smoke" in c for c in pod.commands)


def test_sweep_lists_and_deletes_only_this_launchers_pods():
    api = FakeApi()
    api.pods = {"a": {"id": "a", "name": lr.PREFIX + "x"}, "b": {"id": "b", "name": "someone-else"}}
    assert lr.cmd_sweep(lr.parse(["sweep"]), api) == 1 and api.deleted == []
    assert lr.cmd_sweep(lr.parse(["sweep", "--delete"]), api) == 0 and api.deleted == ["a"]
    assert list(api.pods) == ["b"]


def test_fetched_tar_with_unsafe_paths_is_refused():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        member = tarfile.TarInfo("results/../../evil")
        tar.addfile(member, io.BytesIO(b""))
    with pytest.raises(ValueError):
        lr.safe_members(buffer.getvalue(), "results")


def test_plan_prints_cost_bound_without_creating(quiet, capsys):
    api = FakeApi(balance=23.07)
    assert lr.cmd_plan(lr.parse(["plan", "--devices", "l4"]), api) == 0
    out = capsys.readouterr().out
    assert "Cost bound" in out and "$23.07" in out and "NVIDIA L4 on SECURE: $0.69" in out
    assert all(method == "GET" for method, _p, _b in api.calls)


def test_pod_scripts_parse():
    assert subprocess.run(["bash", "-n", str(lr.START_SCRIPT)]).returncode == 0
    assert subprocess.run(["sh", "-n", str(KERNELS / lr.RUN_SCRIPT)]).returncode == 0


# ------------------------------------------------------------ review fixes
def test_running_pod_without_a_direct_address_fails_fast(monkeypatch):
    clock = {"t": 0.0}
    monkeypatch.setattr(lr, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(lr, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    monkeypatch.setattr(lr, "ssh", lambda *a, **k: pytest.fail("no address, so no SSH attempt"))
    api = FakeApi()
    api.pods["p1"] = {"id": "p1", "status": "STARTING", "ssh": {"proxy": {"host": "ssh.runpod.io"}, "direct": None}}
    states = iter(["STARTING"] * 30 + ["RUNNING"] * 100)  # five minutes of image pull, then a running pod
    original = api.call

    def call(method, path, body=None):
        if path == "/pods/p1":
            api.pods["p1"]["status"] = next(states)
        return original(method, path, body)

    api.call = call
    with pytest.raises(lr.PodError, match="no direct SSH address"):
        lr.wait_for_ssh(api, "p1", "key", minutes=25)
    assert 300 + lr.NO_DIRECT_MINUTES * 60 <= clock["t"] < 300 + lr.NO_DIRECT_MINUTES * 60 + 30


def test_pod_guard_settings_reach_the_pod():
    body = lr.pod_body(PLAN, job("l4"), "mlsysim-c-test", 40, [], "12.9")
    assert body["env"]["MLSYSIM_C_NO_RUN_MINUTES"] == str(lr.NO_RUN_MINUTES)
    assert lr.NO_RUN_MINUTES * 60 > 120  # well past sshd's install and the upload


def test_collect_refuses_a_run_from_another_pod(quiet, monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(lr, "ssh", FakePod("a100", fail_fetch=True))
    lr.cmd_run(lr.parse(["run", "--spend", "--devices", "a100", "--fetch-minutes", "0"]), api)
    run_dir, record = one_record(quiet / "runs")
    calls = len(api.calls)
    with pytest.raises(SystemExit, match="was run on pod"):
        lr.cmd_collect(lr.parse(["collect", "some-other-pod", run_dir.name]), api)
    assert len(api.calls) == calls and launchlib.read_record(run_dir) == record


def guard(tmp_path, **env):
    full = dict(os.environ, MLSYSIM_C_GUARD_ONLY="1", MLSYSIM_C_WORK=str(tmp_path), MLSYSIM_C_GUARD_POLL_S="1",
                MLSYSIM_C_IDLE_S="1", MLSYSIM_C_NO_RUN_S="2", MLSYSIM_C_END_EPOCH=str(int(time.time()) + 600))
    full.update(env)
    return subprocess.Popen(["bash", str(lr.START_SCRIPT)], env=full)


def test_pod_guard_ends_a_pod_where_no_run_started(tmp_path):
    proc = guard(tmp_path)
    assert proc.wait(timeout=20) == 0
    assert "no run started" in (tmp_path / "guard.log").read_text()


def test_pod_guard_ends_a_pod_whose_run_died_without_an_exit_code(tmp_path):
    (tmp_path / "run.pid").write_text("999999\n")
    proc = guard(tmp_path)
    assert proc.wait(timeout=20) == 0
    assert "gone without an exit code" in (tmp_path / "guard.log").read_text()


def test_pod_guard_waits_for_a_live_run_then_its_idle_time(tmp_path):
    run = subprocess.Popen(["sleep", "30"])
    try:
        (tmp_path / "run.pid").write_text(f"{run.pid}\n")
        proc = guard(tmp_path, MLSYSIM_C_IDLE_S="2")
        with pytest.raises(subprocess.TimeoutExpired):
            proc.wait(timeout=4)  # past NO_RUN_S, but the run is alive
        (tmp_path / "exit_code").write_text("0\n")
        assert proc.wait(timeout=20) == 0
        assert "ended 2s ago" in (tmp_path / "guard.log").read_text()
    finally:
        run.kill()
        if proc.poll() is None:
            proc.kill()


def fake_pod_tree(tmp_path, setup_code=0):
    prefix = tmp_path / "opt"
    (prefix / "kernels" / "container").mkdir(parents=True)
    (prefix / "kernels" / "container" / "setup.sh").write_text(
        f'printf "%s|%s" "$PATH" "${{LD_LIBRARY_PATH:-}}" > "{tmp_path}/setup-env"\nexit {setup_code}\n')
    (prefix / "venv" / "bin").mkdir(parents=True)
    python = prefix / "venv" / "bin" / "python"
    python.write_text(f'#!/bin/sh\necho "$@" > "{tmp_path}/session-args"\nexit 0\n')
    python.chmod(0o755)
    environ = tmp_path / "environ"
    environ.write_bytes(b"PATH=/image/bin:/usr/bin:/bin\0LD_LIBRARY_PATH=/image/lib\0PUBLIC_KEY=ssh-ed25519 x\0")
    env = dict(os.environ, MLSYSIM_C_PREFIX=str(prefix), MLSYSIM_C_WORK=str(tmp_path / "work"),
               MLSYSIM_C_PROC1_ENVIRON=str(environ), MLSYSIM_C_PYTHON_LINK=str(tmp_path / "python-link"),
               PATH="/usr/bin:/bin")
    env.pop("LD_LIBRARY_PATH", None)
    return env


def test_pod_run_takes_the_image_path_and_puts_nvcc_first(tmp_path):
    env = fake_pod_tree(tmp_path)
    proc = subprocess.run(["sh", str(KERNELS / lr.RUN_SCRIPT), "l4", "--passes", "1"], env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    path, ld = (tmp_path / "setup-env").read_text().split("|")
    assert path.split(":")[:2] == ["/usr/local/cuda/bin", "/image/bin"] and ld == "/image/lib"
    assert (tmp_path / "session-args").read_text().split() == ["-m", "suite.run", "session", "--device-key", "l4",
                                                               "--out", str(tmp_path / "work" / "results"),
                                                               "--passes", "1"]
    assert (tmp_path / "work" / "exit_code").read_text().strip() == "0"
    assert (tmp_path / "work" / "run.pid").read_text().strip().isdigit()


def test_pod_run_reports_a_failed_setup(tmp_path):
    env = fake_pod_tree(tmp_path, setup_code=3)
    proc = subprocess.run(["sh", str(KERNELS / lr.RUN_SCRIPT), "l4"], env=env, capture_output=True, text=True,
                          timeout=60)
    assert proc.returncode == lr.FAILED_SETUP
    assert (tmp_path / "work" / "exit_code").read_text().strip() == str(lr.FAILED_SETUP)
    assert not (tmp_path / "session-args").exists()
