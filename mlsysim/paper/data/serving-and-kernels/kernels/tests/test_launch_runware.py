"""Tests for launch_runware.py with the Runware API faked. No network and no spend."""

from __future__ import annotations

import email.message
import io
import json
import os
import re
import sys
import types
import urllib.error
import zipfile
from pathlib import Path

import pytest

KERNELS = Path(__file__).resolve().parents[1]
if str(KERNELS) not in sys.path:
    sys.path.insert(0, str(KERNELS))

import grid  # noqa: E402
import launch_runware as lr  # noqa: E402
import launchlib  # noqa: E402
from suite import server  # noqa: E402

PLAN = grid.load_plan()
TASKS_PER_SESSION = PLAN["passes"] * (len(PLAN["units"]) + 1)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class FakeRunware(lr.Api):
    """Just enough of the Runware Serverless API for one app. Records every call."""

    def __init__(self, app="mlsysim-c-a100"):
        super().__init__("test-key-never-printed", base="https://fake.invalid/v1", opener=None, sleep=lambda s: None)
        self.app = app
        self.calls = []
        self.tasks = {}
        self.order = []
        self.app_status = "active"
        self.worker = lambda fake: "ready"
        self.polls_to_finish = 2
        self.max_live = 0
        self.gpu_hash = "h1"
        self.env_exit = 0
        self.fail_cold = False
        self.cold_done = False
        self.poll_error = None
        self.amount = "200.00"
        self.stopping_flags = []
        self.resumes = 0
        self.old_workers = []
        self.stop_answer = lambda fake: 202
        self.builds = [{"id": "b0", "status": "ready", "versionId": "v0", "createdAt": "2026"}]
        self.resume_polls = 0  # GETs that read initializing after a resume
        self.polls_left = 0

    def live(self):
        return [t for t in self.order if self.tasks[t]["status"] == "pending"]

    def call(self, method, path, body=None, query=None, retry=True, tries=6):
        self.calls.append((method, path, body, query))
        app = f"/apps/{self.app}"
        if method == "POST" and path == f"{app}/invoke-async/run":
            if self.app_status != "active":  # the real API refuses a task while the app is not active
                return 409, {"detail": f"app does not accept task invocation while {self.app_status}"}
            self.tasks[body["taskId"]] = {"id": body["taskId"], "status": "pending", "payload": body["payload"],
                                          "polls": 0}
            self.order.append(body["taskId"])
            self.max_live = max(self.max_live, len(self.live()))
            return 202, {"id": body["taskId"], "status": "pending"}
        match = re.fullmatch(rf"{app}/tasks/([0-9a-f-]+)", path)
        if method == "GET" and match:
            if self.poll_error is not None:
                raise self.poll_error
            return 200, self._advance(match.group(1))
        if method == "GET" and path == f"{app}/workers":  # a resume brings a new worker id
            state = self.worker(self)  # a status, or a dict with status and statusOccurredAt
            row = {"id": f"w{self.resumes}", **(state if isinstance(state, dict) else {"status": state})}
            return 200, {"data": [row, *self.old_workers]}
        if method == "POST" and path == f"{app}/resume":
            self.app_status = "initializing" if self.resume_polls else "active"
            self.polls_left = self.resume_polls
            self.resumes += 1
            return 202, {}
        if method == "GET" and path == app and self.app_status == "initializing" and self.polls_left > 0:
            self.polls_left -= 1
            if self.polls_left <= 0:
                self.app_status = "active"
            return 200, {"status": "initializing"}
        if method == "POST" and path in (f"{app}/stop", f"{app}/tasks/cancel"):
            self.stopping_flags.append((path.rsplit("/", 1)[-1], lr._STOPPING))
            if path.endswith("/stop"):
                code = self.stop_answer(self)
                if code == 202:
                    self.app_status = "stopped"
                return code, {}
            for t in self.live():
                self.tasks[t]["status"] = "canceled"
            return 202, {}
        if method == "DELETE" and path == app:
            self.app_status = "deleting"
            return 202, {}
        if method == "GET" and path == f"{app}/builds":
            return 200, {"data": self.builds}
        if method == "GET" and path == app:
            return 200, {"status": self.app_status}
        if method == "GET" and path == "/gpu-types":
            return 200, {"data": [{"id": "a100", "availability": "available", "pricing": {"perSecond": "0.000694"}}]}
        if method == "GET" and path == "/credit-pool":
            return 200, {"status": "healthy", "availableBalance": {"amount": self.amount, "currency": "USD"}}
        raise AssertionError(f"unexpected call {method} {path}")

    def _advance(self, task_id):
        task = self.tasks[task_id]
        if self.fail_cold and not self.cold_done:
            for t in self.live():
                self.tasks[t].update(status="failed", error="no worker started the task in 15 minutes")
            self.cold_done = True
        live = self.live()
        if task["status"] == "pending" and live and live[0] == task_id:  # only the oldest one runs
            task["polls"] += 1
            if task["polls"] >= self.polls_to_finish:
                p = task["payload"]
                result = {"unit": p["unit"], "pass": p["pass"], "device_key": p["device_key"],
                          "gpu_hash_start": self.gpu_hash, "gpu_hash_end": self.gpu_hash}
                code = 0
                if p["unit"] == "env":
                    code = self.env_exit
                    result.update(ok=code == 0, failures=[] if code == 0 else ["clock"])
                task.update(status="completed", output={"exit": code, "stderr_tail": "", "result": result})
        return {k: v for k, v in task.items() if k not in ("payload", "polls")}


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(launchlib, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(launchlib, "PILOT_DIR", tmp_path / "pilot-runs")
    monkeypatch.setattr(launchlib, "SALT_PATH", tmp_path / "salt" / "salt")
    monkeypatch.setattr(lr, "APP_STATE", tmp_path / "salt" / "runware-apps.json")
    return tmp_path


def session(fake, tmp_path, clock, passes=None):
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    return lr.Session(fake, PLAN, "a100", run_dir, "ab" * 16, passes or PLAN["passes"], False, 2.0, clock,
                      clock.sleep)


# ------------------------------------------------------------ the queue
def test_one_task_queued_ahead_in_plan_order(tmp_path):
    fake, clock = FakeRunware(), Clock()
    s = session(fake, tmp_path, clock)
    s.run()
    assert fake.max_live == 2 and s.max_outstanding == 2
    sent = [(fake.tasks[t]["payload"]["pass"], fake.tasks[t]["payload"]["unit"]) for t in fake.order]
    assert sent == [(j["pass"], j["unit"]) for j in lr.session_jobs(PLAN, PLAN["passes"])]
    assert len(sent) == TASKS_PER_SESSION
    assert all(fake.tasks[t]["payload"]["salt"] == "ab" * 16 for t in fake.order)
    first = json.loads((tmp_path / "run" / "pass1" / "00_env.json").read_text())
    assert first["unit"] == "env" and first["gpu_hash_start"] == "h1"
    names = {p.name for p in (tmp_path / "run" / "pass1").iterdir()}
    assert {f"{i:02d}_{server_name}.json" for i, server_name in
            enumerate(["env", *(u.replace(":", "__") for u in grid.pass_order(PLAN, 1))])} == names


def test_cold_start_failures_are_sent_once_more(tmp_path):
    fake, clock = FakeRunware(), Clock()
    fake.fail_cold = True
    fake.worker = lambda f: "ready" if len(f.order) > 2 else "pulling"
    s = session(fake, tmp_path, clock, passes=1)
    s.run()
    tasks = json.loads((tmp_path / "run" / "tasks.json").read_text())
    assert [t["attempt"] for t in tasks[:4]] == [1, 1, 2, 2]
    assert [t["unit"] for t in tasks[:4]] == ["env", tasks[1]["unit"], "env", tasks[1]["unit"]]
    assert sum(t["status"] == "completed" for t in tasks) == len(PLAN["units"]) + 1


def test_failure_after_a_ready_worker_aborts(tmp_path):
    fake, clock = FakeRunware(), Clock()
    fake.fail_cold = True  # the worker reads ready, so this is not a cold start
    with pytest.raises(lr.Aborted, match="ended failed"):
        session(fake, tmp_path, clock).run()


def test_env_failure_aborts(tmp_path):
    fake, clock = FakeRunware(), Clock()
    fake.env_exit = 2
    with pytest.raises(lr.Aborted, match="environment check failed in pass 1"):
        session(fake, tmp_path, clock).run()


def test_gpu_change_aborts(tmp_path):
    fake, clock = FakeRunware(), Clock()
    original = fake._advance

    def advance(task_id):
        fake.gpu_hash = "h2" if len([t for t in fake.order if fake.tasks[t]["status"] == "completed"]) >= 3 else "h1"
        return original(task_id)

    fake._advance = advance
    with pytest.raises(lr.Aborted, match="GPU changed"):
        session(fake, tmp_path, clock).run()


# ------------------------------------------------------------ watchdog
def test_watchdog_unhealthy_twice(tmp_path):
    fake, clock = FakeRunware(), Clock()
    fake.polls_to_finish = 10**9
    states = iter(["loading", "unhealthy", "loading", "unhealthy"] + ["unhealthy"] * 100)
    fake.worker = lambda f: next(states)
    with pytest.raises(lr.Aborted, match="unhealthy 2 times"):
        session(fake, tmp_path, clock).run()


def test_watchdog_counts_the_restarts_of_a_crash_loop(tmp_path):
    """2026-12-19 pilot: a worker that crashed at start read unhealthy on every poll, and only
    statusOccurredAt moved, so counting status changes alone never reached two."""
    fake, clock = FakeRunware(), Clock()
    fake.polls_to_finish = 10**9
    restarts = iter(range(10**6))
    fake.worker = lambda f: {"status": "unhealthy", "statusOccurredAt": f"t{next(restarts)}"}
    with pytest.raises(lr.Aborted, match="unhealthy 2 times"):
        session(fake, tmp_path, clock).run()
    assert clock.t < 3 * lr.WORKER_POLL_S


def test_watchdog_worker_unhealthy_too_long(tmp_path):
    fake, clock = FakeRunware(), Clock()
    fake.polls_to_finish = 10**9
    fake.worker = lambda f: {"status": "unhealthy", "statusOccurredAt": "t0"}
    with pytest.raises(lr.Aborted, match="unhealthy for 5 minutes"):
        session(fake, tmp_path, clock).run()
    assert lr.UNHEALTHY_GRACE_S <= clock.t < lr.UNHEALTHY_GRACE_S + 2 * lr.WORKER_POLL_S


def test_watchdog_no_progress(tmp_path):
    fake, clock = FakeRunware(), Clock()
    fake.polls_to_finish = 10**9
    with pytest.raises(lr.Aborted, match="nothing advanced for 20 minutes"):
        session(fake, tmp_path, clock).run()
    assert lr.NO_PROGRESS_LIMIT_S < clock.t < lr.NO_PROGRESS_LIMIT_S + 120


# ------------------------------------------------------------ verdicts and stopping
def test_full_session_counts_then_repeats(dirs):
    fake, clock = FakeRunware(), Clock()
    source = {"sourceId": "s1", "sha256": "x"}
    first = lr.run_one_session(fake, PLAN, "a100", 2.5, source, PLAN["passes"], False, False, 1.6, clock, clock.sleep)
    assert first["status"] == "counted" and first["gpu_hash"] == "h1"
    assert first["provider"] == "runware" and first["cloud"] is None and first["gpu_type"] == "a100"
    assert len(first["task_ids"]) == TASKS_PER_SESSION and first["price_per_hour_usd"] == 2.5
    assert first["app_status_after"] == "stopped" and fake.app_status == "stopped"
    second = lr.run_one_session(fake, PLAN, "a100", 2.5, source, PLAN["passes"], False, False, 1.6, clock,
                                clock.sleep)
    assert second["status"] == "repeat" and second["stopped_early"] and second["gpu_hash"] == "h1"
    assert len(second["task_ids"]) <= 2  # the env unit and the one task queued behind it
    assert fake.app_status == "stopped"
    fake.gpu_hash = "h2"  # a different GPU counts
    third = lr.run_one_session(fake, PLAN, "a100", 2.5, source, PLAN["passes"], False, False, 1.6, clock,
                               clock.sleep)
    assert third["status"] == "counted" and len(third["task_ids"]) == TASKS_PER_SESSION


def test_session_waits_for_the_resume_before_invoking(dirs):
    """2026-12-19 pilot: the first task went out a second after the resume and got 409 while stopped."""
    fake, clock = FakeRunware(), Clock()
    fake.app_status, fake.resume_polls = "stopped", 3
    record = lr.run_one_session(fake, PLAN, "a100", 2.5, {"sourceId": "s1"}, 1, False, True, 1.6, clock,
                                clock.sleep)
    assert record["status"] == "counted" and fake.resumes == 1
    first_invoke = next(i for i, c in enumerate(fake.calls) if c[1].endswith("/invoke-async/run"))
    resume = next(i for i, c in enumerate(fake.calls) if c[1].endswith("/resume"))
    reads = [c for c in fake.calls[resume:first_invoke] if c[:2] == ("GET", "/apps/mlsysim-c-a100")]
    assert len(reads) >= 3  # it read the status until active


def test_pilot_sessions_run_in_full_on_a_known_gpu(dirs):
    fake, clock = FakeRunware(), Clock()
    source = {"sourceId": "s1", "sha256": "x"}
    first = lr.run_one_session(fake, PLAN, "a100", 2.5, source, PLAN["passes"], False, False, 1.6, clock, clock.sleep)
    assert first["status"] == "counted"
    pilot = lr.run_one_session(fake, PLAN, "a100", 2.5, source, PLAN["passes"], False, True, 1.6, clock, clock.sleep)
    assert pilot["status"] == "counted" and len(pilot["task_ids"]) == TASKS_PER_SESSION
    on_disk = launchlib.read_record(next(p for p in launchlib.RUNS_DIR.iterdir() if p.name.endswith("-1")))
    assert on_disk["status"] in ("counted", "repeat")


def test_session_stops_app_on_error_and_signal(dirs):
    for error in (lr.LaunchError("boom"), lr._Signal("signal 15")):
        fake, clock = FakeRunware(), Clock()
        fake.poll_error = error
        record = lr.run_one_session(fake, PLAN, "a100", 2.5, {"sourceId": "s1"}, 1, False, True, 1.6, clock,
                                    clock.sleep)
        assert record["status"] == "voided" and record["reason"].startswith("aborted")
        assert fake.app_status == "stopped"
        assert ("POST", "/apps/mlsysim-c-a100/tasks/cancel", None, None) in fake.calls
        stops = [flag for name, flag in fake.stopping_flags if name == "stop"]
        assert stops and all(stops)  # signals are ignored while stopping
        assert fake.stopping_flags[-1] == ("cancel", True)  # the queue is canceled again once stopped


def test_signal_handler():
    with pytest.raises(lr._Signal):
        lr._on_signal(15, None)
    lr._STOPPING = True
    try:
        assert lr._on_signal(15, None) is None
    finally:
        lr._STOPPING = False


def run_args(**changes):
    base = {"spend": True, "pilot": True, "devices": ["a100"], "smoke": False, "passes": 1, "once": False,
            "max_hours": 1.6}
    base.update(changes)
    return types.SimpleNamespace(**base)


class Exploding(lr.Api):
    def __init__(self):
        super().__init__("k")

    def call(self, *args, **kwargs):
        raise AssertionError("the API was called")


class ReadOnly(lr.Api):
    """Answers the catalog and balance reads, and fails on anything else."""

    def __init__(self, amount):
        super().__init__("k")
        self.amount = amount

    def call(self, method, path, body=None, query=None, retry=True, tries=6):
        if method == "GET" and path == "/gpu-types":
            return 200, {"data": [{"id": "a100", "availability": "available", "pricing": {"perSecond": "0.000694"}}]}
        if method == "GET" and path == "/credit-pool":
            return 200, {"status": "healthy", "availableBalance": {"amount": self.amount, "currency": "USD"}}
        raise AssertionError(f"unexpected call {method} {path}")


def test_nothing_happens_without_spend(dirs, monkeypatch):
    monkeypatch.setattr(lr, "install_signal_handlers", lambda: None)
    assert lr.cmd_run(run_args(spend=False), api=Exploding()) == 2
    monkeypatch.delenv("RUNWARE_API_KEY", raising=False)
    monkeypatch.setattr(lr, "KEY_PATH", dirs / "no-key")
    assert lr.main(["run", "--devices", "a100", "--min-balance", "0"]) == 2


def test_balance_below_bound_refuses(dirs, monkeypatch):
    monkeypatch.setattr(lr, "install_signal_handlers", lambda: None)
    fake = FakeRunware()
    fake.amount = "1.00"
    with pytest.raises(lr.LaunchError, match="below the bound"):
        lr.cmd_run(run_args(), api=fake)
    assert all(method == "GET" for method, *_ in fake.calls)


def test_run_stops_app_when_setup_fails(dirs, monkeypatch):
    monkeypatch.setattr(lr, "install_signal_handlers", lambda: None)
    monkeypatch.setattr(lr, "prepare_source", lambda api: {"sourceId": "s1", "sha256": "x"})

    def broken(*args, **kwargs):
        raise lr.LaunchError("build failed")

    monkeypatch.setattr(lr, "ensure_app", broken)
    fake = FakeRunware()
    with pytest.raises(lr.LaunchError, match="build failed"):
        lr.cmd_run(run_args(), api=fake)
    assert fake.app_status == "stopped"


def test_run_pilot_session_end_to_end(dirs, monkeypatch):
    monkeypatch.setattr(lr, "install_signal_handlers", lambda: None)
    monkeypatch.setattr(lr, "prepare_source", lambda api: {"sourceId": "s1", "sha256": "x"})
    monkeypatch.setattr(lr, "ensure_app", lambda *a, **k: {"status": "active"})
    clock = Clock()
    fake = FakeRunware()
    assert lr.cmd_run(run_args(smoke=True, pilot=False), api=fake, clock=clock, sleep=clock.sleep) == 0
    runs = list(launchlib.PILOT_DIR.iterdir())  # a smoke session goes to pilot-runs
    assert len(runs) == 1 and not launchlib.RUNS_DIR.exists()
    record = launchlib.read_record(runs[0])
    assert record["status"] == "counted" and record["smoke"] is True and record["passes"] == 1
    assert all(fake.tasks[t]["payload"]["smoke"] is True for t in fake.order)
    assert all(fake.tasks[t]["payload"]["salt"] == launchlib.salt() for t in fake.order)


# ------------------------------------------------------------ app setup and upload
def test_ensure_app_creates_with_the_planned_configuration(dirs):
    fake = FakeRunware()
    created = {}
    base_call = fake.call

    def call(method, path, body=None, query=None, retry=True, tries=6):
        if method == "GET" and path == "/apps/mlsysim-c-a100":
            return (200, {"status": "active", "activeVersionId": "v1"}) if created else (404, {"title": "Not Found"})
        if method == "POST" and path == "/apps":
            created.update(body)
            return 201, {"appId": body["appId"], "status": "initializing"}
        if method == "GET" and path == "/apps/mlsysim-c-a100/builds":
            return 200, {"data": [{"id": "b1", "status": "ready", "versionId": "v1", "createdAt": "2026"}]}
        return base_call(method, path, body, query, retry, tries)

    fake.call = call
    clock = Clock()
    lr.ensure_app(fake, "a100", {"sourceId": "s1", "sha256": "x"}, clock.sleep, clock)
    config = created["configuration"]
    assert created["appSource"] == {"type": "container", "source": {"sourceId": "s1"}}
    assert config["gpuType"] == "a100" and config["maxWorkers"] == 1 and config["idleTtlSecs"] == 600
    assert config["minWorkers"] == 0 and "fallbackGpuType" not in config
    assert config["requestTimeoutSecs"] == 900
    assert json.loads(lr.APP_STATE.read_text())["mlsysim-c-a100"]["sourceId"] == "s1"


def test_upload_flow():
    fake = FakeRunware()
    seen = {}

    def call(method, path, body=None, query=None, retry=True, tries=6):
        seen.setdefault("calls", []).append((method, path, body))
        if path == "/sources":
            return 200, {"data": [{"id": "old", "sha256": "0" * 64, "sourceType": "container"}]}
        if path == "/source-uploads":
            transfer = {"url": "https://upload.invalid/x", "headers": {"Content-Type": "application/zip"}}
            return 201, {"upload": {"id": "u1", "state": "pending"}, "transfer": transfer}
        if path == "/source-uploads/u1/complete":
            return 200, {"id": "u1", "state": "ready", "sourceId": "src-1"}
        raise AssertionError(path)

    def opener(req, timeout):
        seen["put"] = (req.get_method(), req.full_url, req.data, req.get_header("Authorization"))
        return Response(200, b"")

    fake.call = call
    data = lr.build_archive(lr.archive_files())
    out = lr.upload_source(fake, data, opener)
    body = seen["calls"][1][2]
    assert body["sourceType"] == "container" and body["declaredByteLength"] == len(data)
    assert body["sha256"] == out["sha256"] and out["sourceId"] == "src-1"
    assert seen["put"][:3] == ("PUT", "https://upload.invalid/x", data) and seen["put"][3] is None


# ------------------------------------------------------------ archive
def test_archive_is_small_deterministic_and_rooted():
    files = lr.archive_files()
    names = [n for n, _ in files]
    assert len(names) <= lr.MAX_ARCHIVE_FILES
    assert {"Dockerfile", "container.yaml", "grid.py", "plan.json", "suite/server.py", "suite/run.py",
            "container/setup.sh", "container/requirements.lock"} <= set(names)
    data = lr.build_archive(files)
    assert data == lr.build_archive(files)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        entries = zf.namelist()
        assert len(entries) <= 64 and not any(e.endswith("/") for e in entries)
        assert zf.read("Dockerfile") == (KERNELS / "container" / "Dockerfile").read_bytes()
    assert lr.dockerfile_base(KERNELS / "container" / "Dockerfile") == PLAN["container"]["base_image"]


def test_archive_file_limit(tmp_path):
    files = [("Dockerfile", tmp_path / "Dockerfile"), ("container.yaml", tmp_path / "c.yaml")]
    for i in range(63):
        files.append((f"suite/f{i}.py", tmp_path / f"f{i}.py"))
    for _, path in files:
        path.write_text("x")
    with pytest.raises(lr.LaunchError, match="65 files"):
        lr.check_archive_files(files)
    lr.check_archive_files(files[:64])
    with pytest.raises(lr.LaunchError, match="no Dockerfile"):
        lr.check_archive_files(files[1:10])


def test_container_yaml_matches_server_and_launcher():
    yaml = pytest.importorskip("yaml")
    spec = yaml.safe_load((KERNELS / "container" / "container.yaml").read_text())
    dockerfile = (KERNELS / "container" / "Dockerfile").read_text()
    assert spec["configVersion"] == 2
    assert spec["port"] not in (8000, 8888, 8889, 9090)
    assert f"PORT={spec['port']}" in dockerfile and f"EXPOSE {spec['port']}" in dockerfile
    assert spec["probes"] == {"readiness": "/ready", "liveness": "/health"}
    assert spec["timeouts"]["requestSeconds"] == lr.CONFIG["requestTimeoutSecs"] == 900
    assert spec["timeouts"]["startupSeconds"] == lr.CONFIG["startupTimeoutSecs"]
    (endpoint,) = spec["endpoints"]
    assert endpoint["path"] == lr.ENDPOINT
    assert set(endpoint["input"]["properties"]) == server.FIELDS
    assert server.UNIT_TIMEOUT_S < spec["timeouts"]["requestSeconds"]


# ------------------------------------------------------------ HTTP client
class Response:
    def __init__(self, status, body):
        self.status, self._body = status, body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_api_retries_503_and_hides_the_key(capsys):
    attempts = []

    def opener(req, timeout):
        attempts.append(req)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "busy", email.message.Message(),
                                         io.BytesIO(b'{"title":"busy"}'))
        return Response(200, b'{"data": []}')

    api = lr.Api("secret-key-123", base="https://fake.invalid/v1", opener=opener, sleep=lambda s: None)
    assert api.ok("GET", "/gpu-types") == {"data": []}
    assert len(attempts) == 2 and attempts[1].get_header("Authorization") == "Bearer secret-key-123"
    assert "secret-key-123" not in repr(api)
    lr.say(api)
    assert "secret-key-123" not in capsys.readouterr().out


def test_api_error_reports_problem_detail():
    def opener(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 422, "bad", email.message.Message(),
                                     io.BytesIO(b'{"type":"x","detail":"gpuType has no capacity"}'))

    api = lr.Api("k", base="https://fake.invalid/v1", opener=opener, sleep=lambda s: None)
    with pytest.raises(lr.LaunchError, match="422: gpuType has no capacity"):
        api.ok("POST", "/apps", {"appId": "x"}, retry=False)


def test_no_key_in_source_files():
    for name in ("launch_runware.py", os.path.join("suite", "server.py")):
        text = (KERNELS / name).read_text()
        assert "print(api_key" not in text and "say(key" not in text


# ------------------------------------------------------------ review fixes
def failing_unit(fake, unit_index=1, exit_code=1, with_result=True):
    """Make the unit at position unit_index of pass 1 exit with exit_code."""
    original = fake._advance

    def advance(task_id):
        task = original(task_id)
        p = fake.tasks[task_id]["payload"]
        if task["status"] == "completed" and p["pass"] == 1 and p["unit"] == grid.pass_order(PLAN, 1)[unit_index - 1]:
            fake.tasks[task_id]["output"] = {"exit": exit_code, "stderr_tail": "killed after 870 s",
                                             "result": fake.tasks[task_id]["output"]["result"] if with_result else None}
            task = {k: v for k, v in fake.tasks[task_id].items() if k not in ("payload", "polls")}
        return task

    fake._advance = advance


@pytest.mark.parametrize("exit_code,with_result", [("timeout", False), (1, True), (0, False)])
def test_failed_unit_aborts_the_session(tmp_path, exit_code, with_result):
    fake, clock = FakeRunware(), Clock()
    failing_unit(fake, exit_code=exit_code, with_result=with_result)
    with pytest.raises(lr.Aborted, match="exited"):
        session(fake, tmp_path, clock).run()
    assert len(fake.order) <= 4  # env, the failed unit and at most one queued behind it


def test_run_stops_after_a_voided_session(dirs, monkeypatch):
    monkeypatch.setattr(lr, "install_signal_handlers", lambda: None)
    monkeypatch.setattr(lr, "keep_awake", lambda: None)
    monkeypatch.setattr(lr, "prepare_source", lambda api: {"sourceId": "s1", "sha256": "x"})
    monkeypatch.setattr(lr, "ensure_app", lambda *a, **k: {"status": "active"})
    clock, fake = Clock(), FakeRunware()
    failing_unit(fake)
    assert lr.cmd_run(run_args(pilot=False, passes=0), api=fake, clock=clock, sleep=clock.sleep) == 1
    runs = list(launchlib.RUNS_DIR.iterdir())
    assert len(runs) == 1 and launchlib.read_record(runs[0])["status"] == "voided"
    assert fake.resumes == 1


def test_run_stops_after_a_repeat_outside_a_pilot(dirs, monkeypatch):
    monkeypatch.setattr(lr, "install_signal_handlers", lambda: None)
    monkeypatch.setattr(lr, "keep_awake", lambda: None)
    monkeypatch.setattr(lr, "prepare_source", lambda api: {"sourceId": "s1", "sha256": "x"})
    monkeypatch.setattr(lr, "ensure_app", lambda *a, **k: {"status": "active"})
    clock, fake = Clock(), FakeRunware()  # every session lands on the same GPU hash
    assert lr.cmd_run(run_args(pilot=False, passes=0), api=fake, clock=clock, sleep=clock.sleep) == 1
    statuses = sorted(launchlib.read_record(p)["status"] for p in launchlib.RUNS_DIR.iterdir())
    assert statuses == ["counted", "repeat"]
    assert lr.keeps_going({"status": "repeat"}, pilot=True) and not lr.keeps_going({"status": "voided"}, True)


def test_other_pass_counts_go_to_pilot_runs(dirs, monkeypatch):
    monkeypatch.setattr(lr, "install_signal_handlers", lambda: None)
    monkeypatch.setattr(lr, "keep_awake", lambda: None)
    monkeypatch.setattr(lr, "prepare_source", lambda api: {"sourceId": "s1", "sha256": "x"})
    monkeypatch.setattr(lr, "ensure_app", lambda *a, **k: {"status": "active"})
    clock = Clock()
    assert lr.cmd_run(run_args(pilot=False, passes=1), api=FakeRunware(), clock=clock, sleep=clock.sleep) == 0
    assert not launchlib.RUNS_DIR.exists() and len(list(launchlib.PILOT_DIR.iterdir())) == 1


def test_run_keeps_the_mac_awake_and_refuses_hours_over_the_bound(dirs, monkeypatch):
    monkeypatch.setattr(lr, "install_signal_handlers", lambda: None)
    awake = []
    monkeypatch.setattr(lr, "keep_awake", lambda: awake.append(1))
    fake = FakeRunware()
    fake.amount = "1.00"
    with pytest.raises(lr.LaunchError, match="below the bound"):
        lr.cmd_run(run_args(), api=fake)
    assert awake == [1]
    with pytest.raises(lr.LaunchError, match="above the"):
        lr.cmd_run(run_args(max_hours=lr.MAX_HOURS + 0.5), api=Exploding())


def test_cost_bound_covers_the_watchdog_tail_and_the_extra_session():
    assert lr.session_bound(2.0) == pytest.approx((lr.MAX_HOURS + lr.STOP_TAIL_HOURS) * 2.0)
    assert lr.STOP_TAIL_HOURS * 3600 > lr.CONFIG["requestTimeoutSecs"]
    needed = [{"device": "a100", "to_run": 4}, {"device": "b300", "to_run": 0}]
    bounds = lr.cost_bounds(PLAN, needed, {"a100": 2.5, "b300": 9.0})
    one = lr.session_bound(2.5)
    assert bounds["a100"] == pytest.approx((4 * one, (4 + PLAN["extra_sessions_per_device"]) * one))
    assert bounds["b300"] == (0.0, 0.0)


def test_task_404_reads_as_pending_for_a_while(tmp_path):
    fake, clock = FakeRunware(), Clock()
    base_call, misses = fake.call, {"n": 0}

    def call(method, path, body=None, query=None, retry=True, tries=6):
        if method == "GET" and "/tasks/" in path and misses["n"] < 3:
            misses["n"] += 1
            return 404, {"title": "Not Found"}
        return base_call(method, path, body, query, retry, tries)

    fake.call = call
    session(fake, tmp_path, clock, passes=1).run()
    assert misses["n"] == 3


def test_task_404_past_the_grace_gives_up(tmp_path):
    fake, clock = FakeRunware(), Clock()
    base_call = fake.call

    def call(method, path, body=None, query=None, retry=True, tries=6):
        if method == "GET" and "/tasks/" in path:
            return 404, {"title": "Not Found"}
        return base_call(method, path, body, query, retry, tries)

    fake.call = call
    with pytest.raises(lr.LaunchError, match="404"):
        session(fake, tmp_path, clock).run()
    assert lr.TASK_404_GRACE_S <= clock.t < lr.TASK_404_GRACE_S + 120


def test_short_outage_is_ridden_out_and_a_long_one_is_not(tmp_path):
    fake, clock = FakeRunware(), Clock()
    base_call, fails = fake.call, {"n": 0}

    def call(method, path, body=None, query=None, retry=True, tries=6):
        if method == "GET" and "/tasks/" in path and fails["n"] < 5:
            fails["n"] += 1
            raise lr.LaunchError("connection reset")
        return base_call(method, path, body, query, retry, tries)

    fake.call = call
    session(fake, tmp_path, clock, passes=1).run()
    fake2, clock2 = FakeRunware(), Clock()
    fake2.poll_error = lr.LaunchError("no route to host")
    (tmp_path / "b").mkdir()
    with pytest.raises(lr.LaunchError, match="failed for 10 minutes"):
        session(fake2, tmp_path / "b", clock2).run()


def test_collect_reads_results_again_and_judges(dirs):
    fake, clock = FakeRunware(), Clock()
    source = {"sourceId": "s1", "sha256": "x"}
    record = lr.run_one_session(fake, PLAN, "a100", 2.5, source, PLAN["passes"], False, False, 1.6, clock, clock.sleep)
    run_dir = next(launchlib.RUNS_DIR.iterdir())
    assert record["status"] == "counted"
    lost = sorted(run_dir.glob("pass2/*.json"))[1]  # a result the launcher never wrote
    lost.unlink()
    launchlib.write_record(run_dir, dict(record, status="voided", reason="aborted: lost network"))
    calls = len(fake.calls)
    assert lr.cmd_collect(types.SimpleNamespace(run_dir=str(run_dir)), api=fake) == 0
    assert lost.exists() and launchlib.read_record(run_dir)["status"] == "counted"
    assert all(m == "GET" for m, *_ in fake.calls[calls:])  # collect only reads
    with pytest.raises(lr.LaunchError, match="not in"):
        lr.cmd_collect(types.SimpleNamespace(run_dir=str(dirs)), api=fake)


def test_upload_reuses_a_source_with_the_same_digest_and_keys_are_fresh():
    data = lr.build_archive(lr.archive_files())
    sha = __import__("hashlib").sha256(data).hexdigest()
    fake = FakeRunware()
    fake.call = lambda m, p, b=None, q=None, retry=True, tries=6: (
        (200, {"data": [{"id": "src-9", "sha256": sha, "sourceType": "container"}]}) if p == "/sources"
        else pytest.fail(f"unexpected {m} {p}"))
    assert lr.upload_source(fake, data) == {"sourceId": "src-9", "sha256": sha, "state": "ready", "reused": True}
    keys, sources = [], iter([[], [], [], [{"id": "src-7", "sha256": sha, "sourceType": "container"}]])

    def call(method, path, body=None, query=None, retry=True, tries=6):
        if path == "/sources":
            return 200, {"data": next(sources)}
        keys.append(body["idempotencyKey"])
        return 409, {"type": "source-upload-expired"}

    fake.call = call
    with pytest.raises(lr.LaunchError, match="409"):
        lr.upload_source(fake, data)
    assert lr.upload_source(fake, data)["sourceId"] == "src-7"  # a 409 finds the source a concurrent upload made
    assert len(keys) == 2 and keys[0] != keys[1] and all(len(k) <= 255 for k in keys)


def test_stop_is_sent_again_while_initializing_then_the_app_is_deleted(dirs):
    fake, clock = FakeRunware(), Clock()
    fake.app_status = "initializing"
    fake.stop_answer = lambda f: 409 if f.app_status == "initializing" else 202
    clock.t = 0.0
    ticks = {"n": 0}
    base_call = fake.call

    def call(method, path, body=None, query=None, retry=True, tries=6):
        if method == "GET" and path == "/apps/mlsysim-c-a100":
            ticks["n"] += 1
            if ticks["n"] == 4:
                fake.app_status = "active"  # the rollout finished, so stop is now accepted
        return base_call(method, path, body, query, retry, tries)

    fake.call = call
    assert lr.stop_app(fake, "mlsysim-c-a100", clock.sleep, clock) == "stopped"
    assert sum(1 for m, p, *_ in fake.calls if p.endswith("/stop")) == 4
    stuck, clock2 = FakeRunware(), Clock()
    stuck.app_status = "initializing"
    stuck.stop_answer = lambda f: 409
    lr.save_app_state({"mlsysim-c-a100": {"sourceId": "s1"}})
    last = lr.stop_app(stuck, "mlsysim-c-a100", clock2.sleep, clock2)
    deletes = [c for c in stuck.calls if c[0] == "DELETE"]
    assert len(deletes) == 1 and last == "deleting"
    assert "mlsysim-c-a100" not in lr.load_app_state()


def test_queue_is_canceled_before_every_resume(dirs):
    fake, clock = FakeRunware(), Clock()
    lr.run_one_session(fake, PLAN, "a100", 2.5, {"sourceId": "s1"}, 1, False, True, 1.6, clock, clock.sleep)
    posts = [p.rsplit("/", 1)[-1] for m, p, *_ in fake.calls if m == "POST" and not p.endswith("/run")]
    assert posts[:2] == ["cancel", "resume"] and posts[-1] == "cancel"


def test_patch_drops_compute_type_and_clears_a_fallback(dirs):
    fake, clock = FakeRunware(), Clock()
    lr.save_app_state({"mlsysim-c-a100": {"sourceId": "s1"}})
    patches = []
    base_call = fake.call
    live = {"computeType": "gpu", "gpuType": "a100", "fallbackGpuType": "h100", "maxWorkers": 2}

    def call(method, path, body=None, query=None, retry=True, tries=6):
        if method == "GET" and path == "/apps/mlsysim-c-a100":
            return 200, {"status": "stopped", "configuration": live}
        if method == "PATCH":
            patches.append(body)
            return 202, {}
        return base_call(method, path, body, query, retry, tries)

    fake.call = call
    lr.ensure_app(fake, "a100", {"sourceId": "s1", "sha256": "x"}, clock.sleep, clock)
    (body,) = patches
    assert "computeType" not in body["configuration"] and body["configuration"]["fallbackGpuType"] == ""
    assert body["configuration"]["maxWorkers"] == 1
    live["computeType"] = "cpu"
    with pytest.raises(lr.LaunchError, match="cannot be patched"):
        lr.ensure_app(fake, "a100", {"sourceId": "s1", "sha256": "x"}, clock.sleep, clock)


def test_workers_from_before_the_resume_are_ignored(dirs):
    fake, clock = FakeRunware(), Clock()
    fake.old_workers = [{"id": "old-1", "status": "unhealthy"}, {"id": "old-2", "status": "ready"}]
    record = lr.run_one_session(fake, PLAN, "a100", 2.5, {"sourceId": "s1"}, 1, False, True, 1.6, clock,
                                clock.sleep)
    assert record["status"] == "counted"
    assert set(record["workers"]) == {"w1"}  # w0 and the old rows were listed before the resume


def test_min_balance_floor_stops_before_a_session_that_could_cross_it(dirs, monkeypatch):
    monkeypatch.setattr(lr, "install_signal_handlers", lambda: None)
    monkeypatch.setattr(lr, "keep_awake", lambda: None)
    fake = FakeRunware()
    fake.amount = "110.00"
    bound = lr.session_bound(0.000694 * 3600)  # the fake catalog's A100 price
    assert lr.cmd_run(run_args(min_balance=110.0 - bound + 0.01), api=fake) == 1
    assert all(method == "GET" for method, *_ in fake.calls)


def test_min_balance_is_required_on_the_command_line():
    with pytest.raises(SystemExit) as stop:
        lr.main(["run", "--spend", "--devices", "a100"])
    assert stop.value.code == 2  # argparse refuses before any API call


def test_app_with_no_ready_build_is_deleted_and_created_again(dirs):
    """2026-12-19 pilot: the first build failed, the app read stopped, and a resume never made it active."""
    fake, clock = FakeRunware(), Clock()
    world = {"app": {"status": "stopped", "configuration": {"computeType": "gpu", "gpuType": "a100"}},
             "builds": [{"id": "b1", "status": "failed", "versionId": "v1", "createdAt": "2026"}]}
    seen = []

    def call(method, path, body=None, query=None, retry=True, tries=6):
        seen.append((method, path))
        if method == "GET" and path == "/apps/mlsysim-c-a100":
            return (200, world["app"]) if world["app"] else (404, {"title": "Not Found"})
        if method == "DELETE" and path == "/apps/mlsysim-c-a100":
            world["app"] = None
            world["builds"] = []
            return 202, {}
        if method == "POST" and path == "/apps":
            world["app"] = {"status": "active", "activeVersionId": "v2"}
            world["builds"] = [{"id": "b2", "status": "ready", "versionId": "v2", "createdAt": "2026"}]
            return 201, {"appId": body["appId"], "status": "initializing"}
        if method == "GET" and path == "/apps/mlsysim-c-a100/builds":
            return 200, {"data": world["builds"]}
        if method in ("POST",) and path.endswith("/resume"):
            raise AssertionError("an app with no ready build must not be resumed")
        raise AssertionError(f"unexpected call {method} {path}")

    fake.call = call
    lr.save_app_state({"mlsysim-c-a100": {"sourceId": "s2"}})  # same source, so only the failed build triggers it
    lr.ensure_app(fake, "a100", {"sourceId": "s2", "sha256": "y"}, clock.sleep, clock)
    order = [c for c in seen if c[0] in ("DELETE", "POST")]
    assert order == [("DELETE", "/apps/mlsysim-c-a100"), ("POST", "/apps")]


def _app_world(builds):
    """A fake API with one app that is stopped and has the given builds."""
    world = {"app": {"status": "stopped", "configuration": {"computeType": "gpu", "gpuType": "a100"}},
             "builds": builds}
    seen = []

    def call(method, path, body=None, query=None, retry=True, tries=6):
        seen.append((method, path))
        if method == "GET" and path == "/apps/mlsysim-c-a100":
            return (200, world["app"]) if world["app"] else (404, {"title": "Not Found"})
        if method == "DELETE" and path == "/apps/mlsysim-c-a100":
            world["app"], world["builds"] = None, []
            return 202, {}
        if method == "POST" and path == "/apps":
            world["app"] = {"status": "active", "activeVersionId": "v9"}
            world["builds"] = [{"id": "b9", "status": "ready", "versionId": "v9", "createdAt": "2026"}]
            return 201, {"appId": body["appId"], "status": "initializing"}
        if method == "GET" and path == "/apps/mlsysim-c-a100/builds":
            return 200, {"data": world["builds"]}
        if method == "PATCH":
            return 202, {}
        raise AssertionError(f"unexpected call {method} {path}")

    return call, seen


def test_app_built_from_another_source_is_deleted_and_created_again(dirs):
    """A resume would run the old image, which crashed at start in the 2026-12-19 pilot."""
    fake, clock = FakeRunware(), Clock()
    fake.call, seen = _app_world([{"id": "b1", "status": "ready", "versionId": "v1", "createdAt": "2026"}])
    lr.save_app_state({"mlsysim-c-a100": {"sourceId": "s1"}})
    lr.ensure_app(fake, "a100", {"sourceId": "s2", "sha256": "y"}, clock.sleep, clock)
    assert [c for c in seen if c[0] in ("DELETE", "POST")] == [("DELETE", "/apps/mlsysim-c-a100"), ("POST", "/apps")]
    assert lr.load_app_state()["mlsysim-c-a100"]["sourceId"] == "s2"


def test_app_built_from_this_source_is_reused(dirs):
    fake, clock = FakeRunware(), Clock()
    fake.call, seen = _app_world([{"id": "b1", "status": "ready", "versionId": "v1", "createdAt": "2026"}])
    lr.save_app_state({"mlsysim-c-a100": {"sourceId": "s1"}})
    lr.ensure_app(fake, "a100", {"sourceId": "s1", "sha256": "x"}, clock.sleep, clock)
    assert not [c for c in seen if c[0] in ("DELETE", "POST")]


# ------------------------------------------------------------ parallel sessions
def test_slot_apps_have_their_own_names():
    assert lr.app_id("a100") == lr.app_id("a100", 1) == "mlsysim-c-a100"
    assert lr.app_id("a100", 3) == "mlsysim-c-a100-s3"


def test_parallel_floor_counts_every_session_started_together(dirs, monkeypatch):
    monkeypatch.setattr(lr, "install_signal_handlers", lambda: None)
    monkeypatch.setattr(lr, "keep_awake", lambda: None)
    one = lr.session_bound(lr.price_per_hour({"pricing": {"perSecond": "0.000694"}}))
    floor = 200 - 2.5 * one  # room for two sessions, not for four
    args = run_args(pilot=False, passes=0, min_balance=floor, parallel=4, slot=2, once=True)
    assert lr.cmd_run(args, api=ReadOnly("200.00"), clock=Clock()) == 1


def test_slot_beyond_the_sessions_left_runs_nothing(dirs, monkeypatch):
    monkeypatch.setattr(lr, "install_signal_handlers", lambda: None)
    monkeypatch.setattr(lr, "keep_awake", lambda: None)
    for i, gpu in enumerate(("h1", "h2", "h3")):  # three of A100's four Runware sessions are counted
        run_dir = launchlib.RUNS_DIR / f"runware-a100-x-{i}"
        run_dir.mkdir(parents=True)
        launchlib.write_record(run_dir, {"provider": "runware", "device": "a100", "cloud": None,
                                         "status": "counted", "gpu_hash": gpu})
    args = run_args(pilot=False, passes=0, min_balance=0, parallel=2, slot=2, once=True)
    assert lr.cmd_run(args, api=ReadOnly("200.00"), clock=Clock()) == 0


def test_parallel_session_records_its_slot_and_uses_its_app(dirs):
    fake, clock = FakeRunware(app="mlsysim-c-a100-s2"), Clock()
    record = lr.run_one_session(fake, PLAN, "a100", 2.5, {"sourceId": "s1"}, 1, False, True, 1.6, clock,
                                clock.sleep, slot=2, parallel=3)
    assert record["status"] == "counted" and record["app_id"] == "mlsysim-c-a100-s2"
    assert record["slot"] == 2 and record["parallel_sessions"] == 3
    assert all(path.startswith("/apps/mlsysim-c-a100-s2") for _, path, *_ in fake.calls if path.startswith("/apps/"))


def test_app_state_updates_keep_every_app(dirs):
    stale = lr.load_app_state()  # a launcher read the file before another one wrote it
    lr.update_app_state("mlsysim-c-a100", {"sourceId": "s1"})
    lr.update_app_state("mlsysim-c-a100-s2", {"sourceId": "s1"})
    assert stale == {} and set(lr.load_app_state()) == {"mlsysim-c-a100", "mlsysim-c-a100-s2"}
    lr.update_app_state("mlsysim-c-a100", None)
    assert set(lr.load_app_state()) == {"mlsysim-c-a100-s2"}


def test_stop_covers_every_slot(dirs, monkeypatch):
    stopped = []
    monkeypatch.setattr(lr, "stop_app", lambda api, app, *a, **k: stopped.append(app) or "stopped")
    lr.cmd_stop(types.SimpleNamespace(devices=["a100", "h100"], slots=[1, 2]), api=Exploding())
    assert stopped == ["mlsysim-c-a100", "mlsysim-c-a100-s2", "mlsysim-c-h100", "mlsysim-c-h100-s2"]


def test_session_that_never_got_a_gpu_uses_no_budget(dirs):
    """Runware could not place the worker: it stays pending until the no-progress limit."""
    fake, clock = FakeRunware(), Clock()
    fake.worker = lambda f: "pending"
    fake.polls_to_finish = 10**9
    before = launchlib.sessions_needed(PLAN, "runware")
    record = lr.run_one_session(fake, PLAN, "a100", 2.5, {"sourceId": "s1"}, PLAN["passes"], False, False, 1.6,
                                clock, clock.sleep)
    assert record["status"] == "no_gpu" and "nothing advanced" in record["reason"]
    assert record["billed_usd_estimate"] == 0
    assert launchlib.sessions_needed(PLAN, "runware") == before
    assert not lr.keeps_going(record, pilot=False)


def test_session_with_a_charged_worker_but_no_result_is_voided(dirs):
    fake, clock = FakeRunware(), Clock()
    fake.polls_to_finish = 10**9  # the worker is ready and charged, but no task ever finishes
    record = lr.run_one_session(fake, PLAN, "a100", 2.5, {"sourceId": "s1"}, PLAN["passes"], False, False, 1.6,
                                clock, clock.sleep)
    assert record["status"] == "voided" and record["billed_usd_estimate"] > 0
