"""Run part C's sessions on Runware Serverless: one app per device, one worker, one GPU.

    python launch_runware.py plan                                   # no spend: sessions, prices, balance
    python launch_runware.py run --spend --devices a100             # sessions still needed on A100
    python launch_runware.py run --spend --pilot --devices b300 --smoke
    python launch_runware.py run --spend --devices a100 --parallel 4 --slot 2   # one of four parallel launchers
    python launch_runware.py stop --devices h100                    # cancel the queue and stop the app
    python launch_runware.py collect RUN_DIR                        # read a session's task results again

Nothing is created, started or invoked without --spend. The API key is read from
RUNWARE_API_KEY or ~/.runware-api-key and is never printed.

How a session runs (PLAN-C.md, "Runware Serverless"):
- The archive (container/Dockerfile and container/container.yaml at its root,
  plus the files they copy) is uploaded as a source. It has at most 64 files and
  10 MiB, and its bytes depend only on the tree, so an unchanged tree reuses the
  source an earlier upload published (found by its SHA-256).
- An existing app is reused only when this machine recorded that it was built
  from the same source and it has a ready build. Otherwise it is deleted and
  created again, which builds the source.
- The app `mlsysim-c-<device>` runs that source on gpuType <device> with
  maxWorkers 1, minWorkers 0, an idle timeout of 600 s and no fallbackGpuType.
- The session resumes the app, then submits the env unit and each unit of every
  pass in plan order. Exactly one task waits behind the one running, because a
  worker runs one task at a time and a task's record is kept for one hour.
- Each answer's result is written to RUN_DIR/passN/NN_<unit>.json.
- Parallel sessions (`--parallel N`, one launcher per `--slot`) each use their own
  app, so each gets its own worker and a different GPU. Runware gave the same
  A100 to three sessions in a row on 2026-12-19, and two workers cannot share one
  GPU. Each launcher checks that all N bounds fit above the floor.
- A main session stops at its first result when that result names a GPU an
  earlier counted session of the device measured. It is recorded as a repeat.
- The watchdog aborts the session when workers turn unhealthy twice (a crash
  loop counts each restart), when a worker reads unhealthy for 5 minutes, when
  nothing advances for 20 minutes (no task finishes and no worker changes
  state), or when the session passes --max-hours. A unit that exits with a
  nonzero code or returns no result also aborts it.
- The queue is canceled before every resume. The app is stopped and its queue
  canceled at the end of every session, on any error and on SIGINT, SIGTERM or
  SIGHUP, so the next session gets a new worker. Stop is sent again until the app
  reads stopped, and an app that has not stopped after 20 minutes is deleted.
- launchlib.session_verdict decides whether the session counts. The launcher
  stops at the first session that is not counted.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import grid  # noqa: E402
import launchlib  # noqa: E402
from suite.run import safe_name  # noqa: E402

API_BASE = os.environ.get("RUNWARE_SERVERLESS_API", "https://api.serverless.runware.ai/v1")
KEY_PATH = Path(os.environ.get("RUNWARE_API_KEY_FILE", Path.home() / ".runware-api-key"))
APP_STATE = launchlib.SALT_PATH.parent / "runware-apps.json"
PROVIDER = "runware"
ENDPOINT = "run"
MAX_ARCHIVE_FILES = 64
MAX_ARCHIVE_BYTES = 10 * 2**20
ZIP_DATE = (1980, 1, 1, 0, 0, 0)

# PLAN-C.md budget per session. 1.25 at the freeze. The 2026-12-19 pilots measured 1.11 h for an A100
# session, and H100 and B300 sessions project to about 1.5 h with their fp8 units and slower worker starts.
SESSION_HOURS = 1.5
CONTINGENCY = 1.3
MAX_HOURS = SESSION_HOURS * CONTINGENCY  # the watchdog's default and largest session length
CONFIG = {"computeType": "gpu", "gpusPerWorker": 1, "minWorkers": 0, "maxWorkers": 1, "idleTtlSecs": 600,
          "scalingDelaySecs": 90, "requestTimeoutSecs": 900, "startupTimeoutSecs": 600}
# After the watchdog fires, the task in flight may run to requestTimeoutSecs and the
# worker then drains: 900 s plus about 6 minutes, rounded up.
STOP_TAIL_HOURS = 0.35
CREATE_ONLY = ("computeType",)  # api-apps.md: create-time only, a PATCH may not carry it
CHARGED_WORKER = {"loading", "ready", "busy", "unhealthy"}  # pricing.md: the GPU is held in these
READY_WORKER = {"ready", "busy"}

POLL_S = 10.0
WORKER_POLL_S = 30.0
NO_PROGRESS_LIMIT_S = 20 * 60
UNHEALTHY_LIMIT = 2
UNHEALTHY_GRACE_S = 5 * 60
BUILD_LIMIT_S = 90 * 60
STATUS_LIMIT_S = 30 * 60
TASK_404_GRACE_S = 5 * 60  # api-tasks.md: a just-submitted task id can briefly read 404
OUTAGE_LIMIT_S = 10 * 60  # how long task reads may fail before the session is given up
STOP_LIMIT_S = 30 * 60
DELETE_AFTER_S = 20 * 60  # an app that has not stopped by then is deleted, which any state allows


class LaunchError(RuntimeError):
    pass


class Aborted(LaunchError):
    """The watchdog or an operator stopped a session before it finished."""


class RepeatedGPU(Aborted):
    """A main session's first result named a GPU an earlier counted session measured."""


class _Signal(BaseException):
    pass


_STOPPING = False


def say(*parts) -> None:
    try:
        print(launchlib.utc(), *parts, flush=True)
    except (BrokenPipeError, OSError):
        pass


# ---------------------------------------------------------------------- API
def api_key() -> str:
    key = os.environ.get("RUNWARE_API_KEY", "").strip()
    if not key and KEY_PATH.exists():
        key = KEY_PATH.read_text().strip()
    if not key:
        raise LaunchError(f"no Runware API key: set RUNWARE_API_KEY or write it to {KEY_PATH}")
    return key


class Api:
    """JSON over HTTPS with the bearer key. Retries on 429, 502, 503 and lost connections."""

    def __init__(self, key: str, base: str = API_BASE, opener=urllib.request.urlopen, sleep=time.sleep):
        self._key = key
        self.base = base.rstrip("/")
        self._open = opener
        self._sleep = sleep

    def __repr__(self) -> str:
        return f"Api({self.base!r}, key=<hidden>)"

    def call(self, method: str, path: str, body: dict | None = None, query: dict | None = None,
             retry: bool = True, tries: int = 6) -> tuple[int, object]:
        url = self.base + path
        if query:
            url += "?" + urllib.parse.urlencode(query)
        data = json.dumps(body).encode() if body is not None else None
        for attempt in range(tries):
            req = urllib.request.Request(url, data=data, method=method)
            req.add_header("Authorization", f"Bearer {self._key}")
            req.add_header("Accept", "application/json")
            if data is not None:
                req.add_header("Content-Type", "application/json")
            try:
                with self._open(req, timeout=120) as resp:
                    raw = resp.read()
                    return resp.status, (json.loads(raw) if raw else None)
            except urllib.error.HTTPError as error:
                raw = error.read()
                try:
                    payload = json.loads(raw) if raw else None
                except json.JSONDecodeError:
                    payload = {"detail": raw[:500].decode(errors="replace")}
                if retry and error.code in (429, 502, 503) and attempt + 1 < tries:
                    wait = float(error.headers.get("Retry-After") or 0) if error.headers else 0.0
                    self._sleep(max(wait, 2.0 * (attempt + 1)))
                    continue
                return error.code, payload
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if retry and attempt + 1 < tries:
                    self._sleep(2.0 * (attempt + 1))
                    continue
                raise LaunchError(f"{method} {path}: {error}") from error
        raise LaunchError(f"{method} {path}: no answer after {tries} tries")

    def ok(self, method: str, path: str, body: dict | None = None, query: dict | None = None,
           retry: bool = True, expect=(200, 201, 202)) -> object:
        status, payload = self.call(method, path, body, query, retry=retry)
        if status not in expect:
            detail = (payload.get("detail") or payload.get("title")) if isinstance(payload, dict) else payload
            raise LaunchError(f"{method} {path} returned {status}: {detail}")
        return payload


def put_bytes(url: str, data: bytes, headers: dict, opener=urllib.request.urlopen) -> int:
    """The archive upload to the short-lived transfer URL (not an API route, so no bearer key)."""
    req = urllib.request.Request(url, data=data, method="PUT")
    for name, value in (headers or {}).items():
        req.add_header(name, value)
    with opener(req, timeout=300) as resp:
        return resp.status


# ------------------------------------------------------------------ archive
def archive_files(root: Path = HERE) -> list[tuple[str, Path]]:
    """(name in archive, file on disk). The Dockerfile and container.yaml go at the archive root."""
    files = [("Dockerfile", root / "container" / "Dockerfile"),
             ("container.yaml", root / "container" / "container.yaml"),
             ("grid.py", root / "grid.py"),
             ("plan.json", root / "plan.json")]
    for folder in ("suite", "container"):
        for path in sorted((root / folder).iterdir()):
            if path.is_file() and not path.name.startswith(".") and path.suffix not in (".pyc", ".tmp"):
                files.append((f"{folder}/{path.name}", path))
    return files


def check_archive_files(files: list[tuple[str, Path]]) -> None:
    names = [name for name, _ in files]
    if len(names) > MAX_ARCHIVE_FILES:
        raise LaunchError(f"archive has {len(names)} files, over Runware's {MAX_ARCHIVE_FILES}")
    if len(set(names)) != len(names):
        raise LaunchError("archive has a repeated file name")
    for required in ("Dockerfile", "container.yaml"):
        if required not in names:
            raise LaunchError(f"archive has no {required} at its root")
    for _, path in files:
        if not path.is_file():
            raise LaunchError(f"missing archive file {path}")


def build_archive(files: list[tuple[str, Path]]) -> bytes:
    """A zip of files only (no directory entries) whose bytes depend only on names and contents."""
    check_archive_files(files)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name, path in sorted(files):
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            mode = 0o755 if path.suffix == ".sh" else 0o644
            info.external_attr = (0o100000 | mode) << 16
            zf.writestr(info, path.read_bytes())
    data = buffer.getvalue()
    if len(data) > MAX_ARCHIVE_BYTES:
        raise LaunchError(f"archive is {len(data)} bytes, over Runware's {MAX_ARCHIVE_BYTES}")
    return data


def dockerfile_base(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().upper().startswith("FROM "):
            return line.split(None, 1)[1].strip()
    raise LaunchError(f"{path} has no FROM line")


def find_source(api: Api, sha: str, pages: int = 20) -> str | None:
    """The id of an existing container source with this SHA-256 (GET /sources, newest first), or None."""
    cursor = None
    for _ in range(pages):
        page = api.ok("GET", "/sources", query={"limit": 100, **({"cursor": cursor} if cursor else {})})
        for source in page.get("data", []):
            if source.get("sha256") == sha and source.get("sourceType") == "container":
                return source["id"]
        cursor = page.get("nextCursor")
        if not cursor:
            return None
    return None


def upload_source(api: Api, data: bytes, opener=urllib.request.urlopen) -> dict:
    """Reuse the source with this archive's SHA-256, or POST /source-uploads, PUT the bytes, POST complete.

    The idempotency key is fresh for each upload: api-source-uploads.md answers 409 to
    a key replayed after its session became ready, rejected or expired.
    """
    sha = hashlib.sha256(data).hexdigest()
    existing = find_source(api, sha)
    if existing:
        return {"sourceId": existing, "sha256": sha, "state": "ready", "reused": True}
    body = {"declaredByteLength": len(data), "idempotencyKey": f"mlsysim-c-{sha[:16]}-{uuid.uuid4().hex}",
            "sha256": sha, "sourceType": "container"}
    status, created = api.call("POST", "/source-uploads", body)
    if status == 409:  # a concurrent upload of the same bytes may have finished
        existing = find_source(api, sha)
        if existing:
            return {"sourceId": existing, "sha256": sha, "state": "ready", "reused": True}
    if status not in (200, 201, 202):
        detail = (created.get("detail") or created.get("title")) if isinstance(created, dict) else created
        raise LaunchError(f"POST /source-uploads returned {status}: {detail}")
    upload, transfer = created["upload"], created.get("transfer") or {}
    if upload.get("state") == "ready" and upload.get("sourceId"):
        return dict(upload, sha256=sha)
    status = put_bytes(transfer["url"], data, transfer.get("headers") or {}, opener)
    if status not in (200, 201, 204):
        raise LaunchError(f"archive upload returned {status}")
    done = api.ok("POST", f"/source-uploads/{upload['id']}/complete")
    if done.get("state") != "ready" or not done.get("sourceId"):
        raise LaunchError(f"source upload ended {done.get('state')}: {done.get('rejectionReason')}")
    return dict(done, sha256=sha)


def prepare_source(api: Api, root: Path = HERE, opener=urllib.request.urlopen) -> dict:
    plan = grid.load_plan()
    base = dockerfile_base(root / "container" / "Dockerfile")
    if base != plan["container"]["base_image"]:
        raise LaunchError(f"Dockerfile FROM {base} differs from plan.json container.base_image")
    return upload_source(api, build_archive(archive_files(root)), opener)


# ---------------------------------------------------------------------- app
def app_id(device: str, slot: int = 1) -> str:
    """Slot 1 is the device's first app. Parallel sessions use one app per slot, each with its own worker."""
    return f"mlsysim-c-{device}" if slot == 1 else f"mlsysim-c-{device}-s{slot}"


def load_app_state() -> dict:
    return json.loads(APP_STATE.read_text()) if APP_STATE.exists() else {}


def save_app_state(state: dict) -> None:
    APP_STATE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = APP_STATE.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
    tmp.replace(APP_STATE)


def update_app_state(app: str, entry: dict | None) -> None:
    """Set or (with None) remove one app's entry. Parallel launchers share the file, so the
    read and the write happen under one lock and no launcher drops another's entry."""
    import fcntl

    APP_STATE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(APP_STATE.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load_app_state()
        if entry is None:
            if state.pop(app, None) is None:
                return
        else:
            state[app] = entry
        save_app_state(state)


def gpu_catalog(api: Api) -> dict[str, dict]:
    return {g["id"]: g for g in api.ok("GET", "/gpu-types").get("data", [])}


def price_per_hour(gpu: dict) -> float:
    return float(gpu["pricing"]["perSecond"]) * 3600.0


def balance(api: Api) -> float | None:
    """Available prepaid balance in USD, or None when the pool reports none or is not healthy."""
    pool = api.ok("GET", "/credit-pool")
    available = pool.get("availableBalance") or {}
    if pool.get("status") != "healthy" or available.get("amount") is None:
        return None
    return float(available["amount"])


def session_bound(price_h: float) -> float:
    """The most one session can cost: the watchdog's MAX_HOURS plus the task and drain after it fires."""
    return (MAX_HOURS + STOP_TAIL_HOURS) * price_h


def get_app(api: Api, app: str) -> dict | None:
    status, payload = api.call("GET", f"/apps/{app}")
    if status == 404:
        return None
    if status != 200:
        raise LaunchError(f"GET /apps/{app} returned {status}: {payload}")
    return payload


def list_builds(api: Api, app: str) -> list[dict]:
    return api.ok("GET", f"/apps/{app}/builds", query={"limit": 100}).get("data", [])


def wait_build(api: Api, app: str, before: set[str], sleep=time.sleep, clock=time.monotonic,
               limit_s: float = BUILD_LIMIT_S) -> dict:
    """Wait for the newest build whose id is not in `before` to be ready."""
    start = clock()
    while True:
        builds = [b for b in list_builds(api, app) if b["id"] not in before]
        build = max(builds, key=lambda b: b.get("createdAt", "")) if builds else None
        if build and build.get("status") == "ready":
            return build
        if build and build.get("status") in ("failed", "superseded"):
            tail = build.get("logTail")
            tail = "\n".join(tail[-20:]) if isinstance(tail, list) else str(tail or "")[-2000:]
            raise LaunchError(f"build {build['id']} of {app} ended {build['status']}: {build.get('failureSlug')} "
                              f"{build.get('error') or ''}\n{tail}")
        if clock() - start > limit_s:
            raise LaunchError(f"build of {app} did not finish within {limit_s / 60:.0f} minutes")
        sleep(POLL_S * 3)


def wait_status(api: Api, app: str, wanted: set[str], sleep=time.sleep, clock=time.monotonic,
                limit_s: float = STATUS_LIMIT_S, version: str | None = None) -> dict:
    start = clock()
    while True:
        info = get_app(api, app) or {}
        status = info.get("status")
        if status in wanted and (version is None or info.get("activeVersionId") == version):
            return info
        if status in ("failed", "deleting", "deleted"):
            reason = (info.get("health") or {}).get("reason")
            raise LaunchError(f"{app} is {status}: {reason}")
        if clock() - start > limit_s:
            raise LaunchError(f"{app} did not reach {sorted(wanted)} within {limit_s / 60:.0f} minutes "
                              f"(it reads {status})")
        sleep(POLL_S)


def patch_app(api: Api, app: str, body: dict, sleep=time.sleep, tries: int = 20) -> None:
    """PATCH, waiting out the 409 a write gets while a rollout is in flight (deploying.md)."""
    for _ in range(tries):
        status, payload = api.call("PATCH", f"/apps/{app}", body, retry=False)
        if status in (200, 202):
            return
        if status != 409:
            raise LaunchError(f"PATCH /apps/{app} returned {status}: {payload}")
        sleep(POLL_S * 3)
    raise LaunchError(f"PATCH /apps/{app} kept returning 409")


def cancel_queue(api: Api, app: str) -> None:
    """POST tasks/cancel. api-apps.md: a resume runs whatever is still queued, so this comes before each one."""
    path = f"/apps/{app}/tasks/cancel"
    try:
        status, payload = api.call("POST", path)
        if status not in (200, 202, 204, 404, 409):
            say(f"POST {path} returned {status}: {payload}")
    except LaunchError as error:
        say(f"POST {path} failed: {error}")


def resume_app(api: Api, app: str, sleep=time.sleep, clock=time.monotonic) -> dict:
    """Cancel the queue, resume the app and wait until it reads active.

    A stop still in progress is waited out first. A task sent before the app reads
    active is refused with 409 "app does not accept task invocation while stopped"
    (2026-12-19 pilot, one second after the resume).
    """
    cancel_queue(api, app)
    wait_status(api, app, {"stopped", "initializing", "active"}, sleep, clock)
    api.ok("POST", f"/apps/{app}/resume", expect=(200, 202, 409))  # 409 on an app that is already active
    return wait_status(api, app, {"active"}, sleep, clock)


def patch_config(live: dict, config: dict) -> dict:
    """The configuration a PATCH may send: no create-time field, and "" to clear a fallbackGpuType."""
    body = {k: v for k, v in config.items() if k not in CREATE_ONLY}
    if live.get("fallbackGpuType"):
        body["fallbackGpuType"] = ""  # api-apps.md: an empty string clears it
    return body


def ensure_app(api: Api, device: str, source: dict, sleep=time.sleep, clock=time.monotonic,
               slot: int = 1) -> dict:
    """Create the app, or point it at this source and configuration. Returns it once it can take tasks."""
    app = app_id(device, slot)
    config = dict(CONFIG, gpuType=device)
    app_source = {"type": "container", "source": {"sourceId": source["sourceId"]}}
    state = load_app_state()
    current = get_app(api, app)
    if current is not None and current.get("status") not in ("deleting", "deleted"):
        reason = None
        if state.get(app, {}).get("sourceId") != source["sourceId"]:
            # deploying.md: a source update on a stopped app is a 409 until the app is resumed, and a
            # resume runs the app's current image. On 2026-12-19 that image crashed at start. An app
            # built from another source, or one this machine has no record of, is therefore replaced.
            reason = "was not built from this source"
        elif not any(b.get("status") == "ready" for b in list_builds(api, app)):
            # api-versions.md: a build ends ready, failed or superseded. An app with no ready build
            # has no image, so a resume never brings it to active (2026-12-19 pilot).
            reason = "has no ready build"
        if reason is not None:
            # Results are collected per session, so the app has nothing that needs keeping.
            say(f"{app} {reason}, so it is deleted and created again")
            status, payload = api.call("DELETE", f"/apps/{app}")
            if status not in (200, 202, 204, 404):
                raise LaunchError(f"DELETE /apps/{app} returned {status}: {payload}")
            current = get_app(api, app)
            if current is not None:
                current = dict(current, status=current.get("status") if current.get("status") == "deleted"
                               else "deleting")
    if current is not None and current.get("status") in ("deleting", "deleted"):
        start = clock()
        while current is not None and current.get("status") != "deleted":  # the name is released at deleted
            if clock() - start > STATUS_LIMIT_S:
                raise LaunchError(f"{app} is still being deleted after {STATUS_LIMIT_S / 60:.0f} minutes")
            sleep(POLL_S)
            current = get_app(api, app)
        current = None
        update_app_state(app, None)
    build = None
    if current is None:
        name = f"mlsysim-c {device}" if slot == 1 else f"mlsysim-c {device} slot {slot}"
        api.ok("POST", "/apps", {"appId": app, "appName": name, "configuration": config,
                                 "appSource": app_source}, retry=False)
        build = wait_build(api, app, set(), sleep, clock)
    else:
        live = current.get("configuration") or {}
        for key in CREATE_ONLY:
            if live.get(key) not in (None, config[key]):
                raise LaunchError(f"{app} has {key} {live[key]!r}, which cannot be patched. Delete the app.")
        wanted = patch_config(live, config)
        if any(live.get(k) != v for k, v in wanted.items()):
            patch_app(api, app, {"configuration": wanted}, sleep)
    version = build.get("versionId") if build else None
    info = wait_status(api, app, {"active", "stopped"}, sleep, clock, version=version)
    update_app_state(app, {"sourceId": source["sourceId"], "sha256": source.get("sha256"),
                           "updated_utc": launchlib.utc()})
    return info


def stop_app(api: Api, app: str, sleep=time.sleep, clock=time.monotonic, limit_s: float = STOP_LIMIT_S,
             delete_after_s: float = DELETE_AFTER_S) -> str:
    """Cancel queued tasks and stop the app until it reads stopped. Returns the last status seen.

    api-apps.md: stop needs status active or failed, so an app that is still
    initializing answers 409. Stop is sent again on every poll while the app reads
    initializing, active or failed. An app that has not stopped after
    `delete_after_s` is deleted, which any state allows, so a worker that keeps
    crashing cannot bill on. The queue is canceled again once the app is stopped,
    because a task cut off at the stop goes back on the queue (deploying.md).
    """
    global _STOPPING
    previous, _STOPPING = _STOPPING, True
    try:
        cancel_queue(api, app)
        start, last, deleted = clock(), "unknown", False
        while clock() - start < limit_s:
            try:
                info = get_app(api, app)
            except LaunchError as error:
                say(f"reading {app} failed: {error}")
                info = {}
            last = "deleted" if info is None else info.get("status", "unknown")
            if last in ("stopped", "deleted"):
                if last == "stopped":
                    cancel_queue(api, app)
                return last
            if last in ("initializing", "active", "failed"):
                try:
                    status, payload = api.call("POST", f"/apps/{app}/stop")
                    if status not in (200, 202, 204, 404, 409):
                        say(f"POST /apps/{app}/stop returned {status}: {payload}")
                except LaunchError as error:
                    say(f"POST /apps/{app}/stop failed: {error}")
            if not deleted and last != "deleting" and clock() - start >= delete_after_s:
                say(f"{app} still reads {last} after {delete_after_s / 60:.0f} minutes, so it is deleted")
                try:
                    status, payload = api.call("DELETE", f"/apps/{app}")
                    deleted = status in (200, 202, 204, 404)
                    if not deleted:
                        say(f"DELETE /apps/{app} returned {status}: {payload}")
                except LaunchError as error:
                    say(f"DELETE /apps/{app} failed: {error}")
                if deleted:
                    update_app_state(app, None)
            sleep(POLL_S)
        say(f"{app} still reads {last} after {limit_s / 60:.0f} minutes. Check it in the Runware dashboard.")
        return last
    finally:
        _STOPPING = previous


# ------------------------------------------------------------------ session
def session_jobs(plan: dict, passes: int) -> list[dict]:
    jobs = []
    for p in range(1, passes + 1):
        for index, unit in enumerate(["env"] + grid.pass_order(plan, p)):
            jobs.append({"pass": p, "unit": unit, "index": index,
                         "file": f"pass{p}/{index:02d}_{safe_name(unit)}.json"})
    return jobs


def store_result(run_dir: Path, name: str, output: dict) -> dict | None:
    """Write a task output's result to run_dir/name. Returns the parsed result, or None when it has none."""
    text = result = None
    if isinstance(output.get("result"), dict):
        result = output["result"]
        text = json.dumps(result, separators=(",", ":"))
    elif isinstance(output.get("result_text"), str):
        text = output["result_text"]
        result = json.loads(text)
    if text is None or not isinstance(result, dict):
        return None
    path = run_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return result


class Session:
    """One session on one app: submit, keep one task queued ahead, collect, watch."""

    def __init__(self, api: Api, plan: dict, device: str, run_dir: Path, salt: str, passes: int, smoke: bool,
                 max_hours: float, clock=time.monotonic, sleep=time.sleep, known_hashes: dict | None = None,
                 slot: int = 1):
        self.api, self.plan, self.device, self.run_dir = api, plan, device, run_dir
        self.known_hashes = dict(known_hashes or {})  # GPU hash -> the counted session that measured it
        self.app = app_id(device, slot)
        self.salt, self.smoke = salt, smoke
        self.jobs = session_jobs(plan, passes)
        self.max_s = max_hours * 3600
        self.clock, self.sleep = clock, sleep
        self.tasks: list[dict] = []
        self.hashes: set[str] = set()
        self.started = self.first_ready = self.first_charged = self.last_progress = None
        self.max_outstanding = 0
        self.unhealthy = 0
        self.unhealthy_since: dict[str, float] = {}
        self.status_times: dict[str, object] = {}
        self.workers: dict[str, list[str]] = {}
        self.earlier_workers: set[str] = set()
        self._last_worker_poll = None
        self._missing: dict[str, float] = {}
        self._unreachable_since = None

    def note_earlier_workers(self) -> None:
        """Remember the workers listed before the resume. state=all keeps their rows, which say nothing new."""
        data = self.api.ok("GET", f"/apps/{self.app}/workers", query={"state": "all", "limit": 100}).get("data", [])
        self.earlier_workers = {w["id"] for w in data}

    # -- submission and polling
    def submit(self, job: dict) -> dict:
        task_id = str(uuid.uuid4())
        payload = {"unit": job["unit"], "pass": job["pass"], "device_key": self.device, "salt": self.salt,
                   "smoke": self.smoke}
        self.api.ok("POST", f"/apps/{self.app}/invoke-async/{ENDPOINT}", {"taskId": task_id, "payload": payload})
        entry = dict(job, task_id=task_id, submitted_utc=launchlib.utc(), status="pending",
                     attempt=job.get("attempt", 1))
        self.tasks.append(entry)
        self._save_tasks()
        return entry

    def poll(self, entry: dict) -> dict:
        """The task, or {"status": "pending"} while a just-submitted id reads 404 or the API cannot be reached.

        api-tasks.md: a recently returned task id can read 404 for a while, and
        results stay readable for 24 hours, so neither is a reason to give up a
        session at once.
        """
        task_id = entry["task_id"]
        try:
            status, payload = self.api.call("GET", f"/apps/{self.app}/tasks/{task_id}")
        except LaunchError as error:
            now = self.clock()
            if self._unreachable_since is None:
                self._unreachable_since = now
            if now - self._unreachable_since > OUTAGE_LIMIT_S:
                raise LaunchError(f"task reads failed for {OUTAGE_LIMIT_S / 60:.0f} minutes: {error}") from error
            return {"status": "pending"}
        self._unreachable_since = None
        if status == 200 and isinstance(payload, dict):
            self._missing.pop(task_id, None)
            return payload
        if status == 404:
            first = self._missing.setdefault(task_id, self.clock())
            if self.clock() - first <= TASK_404_GRACE_S:
                return {"status": "pending"}
            raise LaunchError(f"task {entry['file']} read 404 for {TASK_404_GRACE_S / 60:.0f} minutes")
        raise LaunchError(f"GET task {entry['file']} returned {status}: {payload}")

    def store(self, entry: dict, task: dict) -> None:
        output = task.get("output") if isinstance(task.get("output"), dict) else {}
        entry.update(status=task.get("status"), completed_utc=task.get("completedAt"), exit=output.get("exit"),
                     stderr_tail=(output.get("stderr_tail") or "")[-2000:],
                     error=task.get("error") or output.get("error"))
        stored = store_result(self.run_dir, entry["file"], output)
        entry["stored"] = stored is not None
        if stored is not None:
            for key in ("gpu_hash_start", "gpu_hash_end"):
                if stored.get(key):
                    self.hashes.add(stored[key])
        self._save_tasks()

    def _save_tasks(self) -> None:
        (self.run_dir / "tasks.json").write_text(json.dumps(self.tasks, indent=1))

    # -- watchdog
    def poll_workers(self, force: bool = False) -> None:
        now = self.clock()
        if not force and self._last_worker_poll is not None and now - self._last_worker_poll < WORKER_POLL_S:
            return
        self._last_worker_poll = now
        try:
            page = self.api.ok("GET", f"/apps/{self.app}/workers", query={"state": "all", "limit": 100})
        except LaunchError as error:  # the no-progress watchdog covers a long outage
            say(f"reading the workers of {self.app} failed: {error}")
            return
        for worker in page.get("data", []):
            if worker["id"] in self.earlier_workers:
                continue
            seen = self.workers.setdefault(worker["id"], [])
            status = worker.get("status")
            occurred = worker.get("statusOccurredAt")
            moved = occurred is not None and occurred != self.status_times.get(worker["id"], occurred)
            self.status_times[worker["id"]] = occurred
            if status == "unhealthy":
                self.unhealthy_since.setdefault(worker["id"], now)
            else:
                self.unhealthy_since.pop(worker["id"], None)
            if seen and seen[-1] == status:
                # api-workers.md: an unhealthy worker whose start failed is retried, and each retry
                # moves statusOccurredAt. On 2026-12-19 a crash loop read unhealthy on every poll, so
                # a restart counts as another unhealthy event. It is not progress.
                if status == "unhealthy" and moved:
                    self.unhealthy += 1
                continue
            seen.append(status)
            self.last_progress = now
            if status == "unhealthy":  # api-workers.md: never became ready or dropped out of ready
                self.unhealthy += 1
            if status in CHARGED_WORKER and self.first_charged is None:
                self.first_charged = now
            if status in READY_WORKER and self.first_ready is None:
                self.first_ready = now

    def check_watchdog(self) -> None:
        now = self.clock()
        if self.unhealthy >= UNHEALTHY_LIMIT:
            raise Aborted(f"workers turned unhealthy {self.unhealthy} times")
        if any(now - since >= UNHEALTHY_GRACE_S for since in self.unhealthy_since.values()):
            raise Aborted(f"a worker read unhealthy for {UNHEALTHY_GRACE_S / 60:.0f} minutes")
        if self.last_progress is not None and now - self.last_progress > NO_PROGRESS_LIMIT_S:
            raise Aborted(f"nothing advanced for {NO_PROGRESS_LIMIT_S / 60:.0f} minutes")
        if self.started is not None and now - self.started > self.max_s:
            raise Aborted(f"session passed {self.max_s / 3600:g} hours")

    # -- main loop
    def run(self) -> None:
        self.started = self.last_progress = self.clock()
        queue = deque(self.jobs)
        outstanding: deque[dict] = deque()
        while queue or outstanding:
            while queue and len(outstanding) < 2:  # the running task plus one queued ahead
                outstanding.append(self.submit(queue.popleft()))
            self.max_outstanding = max(self.max_outstanding, len(outstanding))
            retry = []
            for entry in list(outstanding):
                task = self.poll(entry)
                status = task.get("status")
                if status == "pending":
                    continue
                outstanding.remove(entry)
                self.store(entry, task)
                self.last_progress = self.clock()
                if status == "failed" and entry["attempt"] == 1:
                    self.poll_workers(force=True)
                    if self.first_ready is None:
                        # invoking.md: a task no worker started fails after 15 minutes. Send it once more.
                        retry.append(dict({k: entry[k] for k in ("pass", "unit", "index", "file")}, attempt=2))
                        continue
                if status != "completed":
                    raise Aborted(f"task {entry['file']} ended {status}: {entry.get('error')}")
                if entry["unit"] == "env" and entry.get("exit") != 0:
                    raise Aborted(f"environment check failed in pass {entry['pass']}: "
                                  f"{(entry.get('stderr_tail') or '')[-300:]}")
                if entry.get("exit") != 0 or not entry.get("stored"):
                    # A unit that timed out or crashed leaves the session short, so the rest is not worth paying for.
                    raise Aborted(f"unit {entry['file']} exited {entry.get('exit')!r} "
                                  f"{'with' if entry.get('stored') else 'without'} a result: "
                                  f"{entry.get('error') or (entry.get('stderr_tail') or '')[-300:]}")
                if len(self.hashes) > 1:
                    raise Aborted("the GPU changed during the session")
                repeated = sorted(self.known_hashes[h] for h in self.hashes if h in self.known_hashes)
                if repeated:
                    # A GPU an earlier counted session measured is not a new instance (launchlib). The
                    # env unit reports the hash first, so the session stops there and does not pay for
                    # every pass. The 2026-12-19 pilot got the same A100 in two sessions in a row.
                    raise RepeatedGPU(f"same GPU as {repeated[0]}")
            for job in reversed(retry):
                queue.appendleft(job)
            if not queue and not outstanding:
                break
            self.poll_workers()
            self.check_watchdog()
            self.sleep(POLL_S)


# --------------------------------------------------------------- top level
def _on_signal(signum, _frame):
    if _STOPPING:
        say(f"signal {signum} while stopping the app: still stopping")
        return
    raise _Signal(f"signal {signum}")


def install_signal_handlers() -> None:
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _on_signal)


def run_one_session(api: Api, plan: dict, device: str, price_h: float, source: dict, passes: int, smoke: bool,
                    pilot: bool, max_hours: float, clock=time.monotonic, sleep=time.sleep, slot: int = 1,
                    parallel: int = 1) -> dict:
    """Resume the app, run one session, always stop the app, write the launch record.

    `parallel` is how many sessions of this device were started together, one per slot.
    """
    run_dir = launchlib.new_run_dir(PROVIDER, device, pilot)
    app = app_id(device, slot)
    record = {"provider": PROVIDER, "device": device, "cloud": None, "gpu_type": device, "app_id": app,
              "slot": slot, "parallel_sessions": parallel,
              "price_per_hour_usd": round(price_h, 4), "source_id": source["sourceId"],
              "source_sha256": source.get("sha256"), "passes": passes, "smoke": smoke, "pilot": pilot,
              "started_utc": launchlib.utc(), "status": "running"}
    launchlib.write_record(run_dir, record)
    known = {} if pilot else launchlib.counted_hashes(device, launchlib.RUNS_DIR)
    session = Session(api, plan, device, run_dir, launchlib.salt(), passes, smoke, max_hours, clock, sleep,
                      known_hashes=known, slot=slot)
    failure = repeated = None
    t0 = clock()
    try:
        session.note_earlier_workers()
        resume_app(api, app, sleep, clock)
        say(f"{run_dir.name}: {len(session.jobs)} tasks on {app}")
        session.run()
    except RepeatedGPU as error:
        repeated = str(error)
        say(f"{run_dir.name}: stopped at the first result, {repeated}")
    except (LaunchError, _Signal, KeyboardInterrupt) as error:
        failure = f"aborted: {error}"
        say(f"{run_dir.name}: {failure}")
    finally:
        try:
            session.poll_workers(force=True)
        except (LaunchError, _Signal, KeyboardInterrupt):
            pass
        final = stop_app(api, app, sleep, clock)
        end = clock()
        charged_s = (end - session.first_charged) if session.first_charged is not None else 0.0
        record.update(finished_utc=launchlib.utc(), app_status_after=final,
                      task_ids=[t["task_id"] for t in session.tasks], wall_hours=round((end - t0) / 3600, 4),
                      billed_hours_estimate=round(charged_s / 3600, 4),
                      billed_usd_estimate=round(charged_s / 3600 * price_h, 2),
                      max_outstanding=session.max_outstanding, workers=session.workers)
        if repeated is not None:
            verdict = {"status": "repeat", "reason": repeated, "gpu_hash": next(iter(session.hashes)),
                       "problems": [], "stopped_early": True}
        elif failure is None:
            base = launchlib.PILOT_DIR if pilot else launchlib.RUNS_DIR
            verdict = launchlib.session_verdict(run_dir, device, passes, plan["units"], base)
        elif not session.hashes and session.first_charged is None:
            # No worker was ever charged and no task reported a GPU, so nothing was measured or
            # seen. It uses none of the device's sessions (launchlib.sessions_needed), so a slot
            # Runware cannot place does not take the place of a later session.
            verdict = {"status": "no_gpu", "reason": failure, "gpu_hash": None, "problems": []}
        else:
            gpu_hash = next(iter(session.hashes)) if len(session.hashes) == 1 else None
            verdict = {"status": "voided", "reason": failure, "gpu_hash": gpu_hash, "problems": []}
        record.update(verdict)
        launchlib.write_record(run_dir, record)
        say(f"{run_dir.name}: {record['status']} {record.get('reason') or ''} "
            f"(about {record['billed_hours_estimate']:.2f} GPU h, ${record['billed_usd_estimate']:.2f})")
    return record


def cost_bounds(plan: dict, needed: list[dict], prices: dict[str, float]) -> dict[str, tuple[float, float]]:
    """Per device: (bound for the sessions still to run, bound with the device's extra session too).

    One session costs at most session_bound(price). `run` stops at the first
    session that is not counted, so one invocation runs at most `to_run` sessions.
    A later invocation can still use the extra session, so the second figure adds it.
    """
    extra = plan["extra_sessions_per_device"]
    out = {}
    for n in needed:
        if n["device"] in prices:
            one = session_bound(prices[n["device"]])
            out[n["device"]] = (one * n["to_run"], one * (n["to_run"] + (extra if n["to_run"] else 0)))
    return out


def cmd_plan(args, api: Api | None = None) -> int:
    plan = grid.load_plan()
    api = api or Api(api_key())
    catalog = gpu_catalog(api)
    have = balance(api)
    needed = [n for n in launchlib.sessions_needed(plan, PROVIDER) if not args.devices or n["device"] in args.devices]
    files = archive_files()
    check_archive_files(files)
    prices = {n["device"]: price_per_hour(catalog[n["device"]]) for n in needed if n["device"] in catalog}
    bounds = cost_bounds(plan, needed, prices)
    say(f"archive: {len(files)} files. Balance: " + ("unavailable" if have is None else f"${have:.2f}"))
    say(f"one session costs at most {MAX_HOURS + STOP_TAIL_HOURS:.3f} h of its GPU ({MAX_HOURS:g} h watchdog "
        f"plus {STOP_TAIL_HOURS:g} h for the task in flight and the drain)")
    for n in needed:
        if n["device"] not in prices:
            say(f"{n['device']}: no gpuType {n['device']!r} in the Runware catalog now")
            continue
        planned, with_extra = bounds[n["device"]]
        gpu = catalog[n["device"]]
        say(f"{n['device']}: {n['counted']}/{n['planned']} counted, {n['to_run']} to run, "
            f"${prices[n['device']]:.2f}/h ({gpu.get('availability')}), bound ${planned:.2f}, "
            f"${with_extra:.2f} with the extra session")
    total = sum(b[0] for b in bounds.values())
    total_extra = sum(b[1] for b in bounds.values())
    for label, value in (("total bound", total), ("total bound with extra sessions", total_extra)):
        covered = have is not None and have >= value
        say(f"{label} ${value:.2f}: {'covered' if covered else 'NOT covered'} by the balance")
    return 0


def keep_awake() -> None:
    """On a Mac, keep the machine from idle sleep for as long as this launcher runs (as launch_runpod.py does).

    A Mac that sleeps mid-session stops polling, so the next task can land on a new worker and void the session.
    """
    if sys.platform == "darwin":
        try:
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass


def keeps_going(record: dict, pilot: bool) -> bool:
    """Whether `run` may start the next session after this one: only after a counted one (or a pilot's repeat)."""
    return record.get("status") == "counted" or (pilot and record.get("status") == "repeat")


def cmd_run(args, api: Api | None = None, clock=time.monotonic, sleep=time.sleep) -> int:
    if not args.spend:
        say("Nothing was created. Add --spend to run sessions (run `plan` first).")
        return 2
    plan = grid.load_plan()
    # A smoke session or one with another pass count never counts, so it goes to pilot-runs.
    pilot = args.pilot or args.smoke or args.passes not in (0, plan["passes"])
    passes = args.passes or plan["passes"]
    if args.max_hours > MAX_HOURS + 1e-9:
        raise LaunchError(f"--max-hours {args.max_hours:g} is above the {MAX_HOURS:g} h the cost bound covers")
    slot, parallel = getattr(args, "slot", 1), getattr(args, "parallel", 1)
    if not 1 <= slot <= parallel:
        raise LaunchError(f"--slot {slot} must be between 1 and --parallel {parallel}")
    for device in args.devices:
        if device not in plan["devices"]:
            raise LaunchError(f"unknown device {device!r}")
    api = api or Api(api_key())
    install_signal_handlers()
    keep_awake()
    source = None
    live_app = None
    try:
        for device in args.devices:
            while True:
                need = [n for n in launchlib.sessions_needed(plan, PROVIDER, launchlib.PILOT_DIR if pilot else None)
                        if n["device"] == device]
                if sum(n["to_run"] for n in need) < slot:
                    # Parallel launchers each read the same count, so slot k runs only if k sessions are left.
                    say(f"{device}: no session left to run for slot {slot}")
                    break
                catalog = gpu_catalog(api)
                if device not in catalog:
                    raise LaunchError(f"Runware offers no gpuType {device!r} now")
                price = price_per_hour(catalog[device])
                # Parallel sessions all start against the same balance, so each launcher checks
                # that the bounds of every session started with it fit above the floor.
                have, bound = balance(api), session_bound(price) * parallel
                if have is None or have < bound:
                    raise LaunchError(f"balance {have} is below the bound ${bound:.2f} of {parallel} session(s)")
                floor = getattr(args, "min_balance", None)
                if floor is not None and have - bound < floor:
                    say(f"Stopping: balance ${have:.2f} minus the bound ${bound:.2f} of {parallel} session(s) "
                        f"would go below the floor ${floor:.2f} (--min-balance).")
                    return 1
                if source is None:
                    source = prepare_source(api)
                live_app = app_id(device, slot)
                ensure_app(api, device, source, sleep, clock, slot=slot)
                record = run_one_session(api, plan, device, price, source, passes, args.smoke, pilot,
                                         args.max_hours, clock, sleep, slot=slot, parallel=parallel)
                live_app = None
                if not keeps_going(record, pilot):
                    say(f"Stopping: the session was {record.get('status')}. Read its run folder before running more.")
                    return 1
                if pilot or args.once or parallel > 1:
                    break
    finally:
        if live_app is not None:
            stop_app(api, live_app, sleep, clock)
    return 0


def cmd_stop(args, api: Api | None = None) -> int:
    api = api or Api(api_key())
    for device in args.devices:
        for slot in getattr(args, "slots", [1]):
            say(f"{app_id(device, slot)}: {stop_app(api, app_id(device, slot))}")
    return 0


def cmd_collect(args, api: Api | None = None) -> int:
    """Read a session's tasks again by the ids in its tasks.json, store their results and judge it again.

    For a session given up while its results were still readable (Runware keeps
    them for 24 hours). It reads only, and changes no app.
    """
    run_dir = Path(args.run_dir).resolve()
    allowed = {launchlib.RUNS_DIR.resolve(), launchlib.PILOT_DIR.resolve()}
    if run_dir.parent not in allowed:
        raise LaunchError(f"{run_dir} is not in {launchlib.RUNS_DIR} or {launchlib.PILOT_DIR}")
    record = launchlib.read_record(run_dir) if (run_dir / "launch.json").exists() else {}
    if record.get("provider") != PROVIDER or not record.get("app_id"):
        raise LaunchError(f"{run_dir} has no Runware launch record")
    if record.get("status") == "counted":
        say(f"{run_dir.name} is already counted")
        return 0
    tasks = json.loads((run_dir / "tasks.json").read_text())
    ids = record.get("task_ids")  # absent when the launcher died before it finished the record
    if ids is not None and set(ids) != {t["task_id"] for t in tasks}:
        raise LaunchError(f"{run_dir.name}: tasks.json does not match the task ids in launch.json")
    api = api or Api(api_key())
    latest = {}
    for entry in tasks:  # a retried task replaces the first attempt
        latest[entry["file"]] = entry
    for entry in latest.values():
        status, task = api.call("GET", f"/apps/{record['app_id']}/tasks/{entry['task_id']}")
        if status != 200 or not isinstance(task, dict):
            say(f"{entry['file']}: Runware answered {status}")
            continue
        output = task.get("output") if isinstance(task.get("output"), dict) else {}
        entry.update(status=task.get("status"), exit=output.get("exit"))
        if task.get("status") == "completed" and output.get("exit") == 0:
            entry["stored"] = store_result(run_dir, entry["file"], output) is not None
    (run_dir / "tasks.json").write_text(json.dumps(tasks, indent=1))
    plan = grid.load_plan()
    pilot = run_dir.parent == launchlib.PILOT_DIR.resolve()
    verdict = launchlib.session_verdict(run_dir, record["device"], record["passes"], plan["units"],
                                        launchlib.PILOT_DIR if pilot else launchlib.RUNS_DIR)
    record.update(verdict, collected_utc=launchlib.utc())
    launchlib.write_record(run_dir, record)
    say(f"{run_dir.name}: {record['status']} {record.get('reason') or ''}".rstrip())
    return 0 if record["status"] == "counted" else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--devices", nargs="*", default=[])
    r = sub.add_parser("run")
    r.add_argument("--spend", action="store_true", help="allow creating, starting and invoking apps")
    r.add_argument("--pilot", action="store_true", help="write to pilot-runs/, one session per device")
    r.add_argument("--devices", nargs="+", required=True)
    r.add_argument("--smoke", action="store_true", help="tiny timing minimums, implies --pilot")
    r.add_argument("--passes", type=int, default=0)
    r.add_argument("--once", action="store_true", help="one session per device")
    r.add_argument("--min-balance", type=float, required=True,
                   help="start no session that could take the balance below this many USD (the total spend cap)")
    r.add_argument("--parallel", type=int, default=1,
                   help="sessions of each device started together, one launcher per slot (each runs one session)")
    r.add_argument("--slot", type=int, default=1, help="this launcher's slot, 1 to --parallel, which names its app")
    r.add_argument("--max-hours", type=float, default=MAX_HOURS,
                   help=f"abort a session after this long (default and largest: {MAX_HOURS:g}, which the cost "
                        "bound covers)")
    s = sub.add_parser("stop")
    s.add_argument("--devices", nargs="+", required=True)
    s.add_argument("--slots", nargs="+", type=int, default=[1], help="the slot apps to stop (default 1)")
    c = sub.add_parser("collect")
    c.add_argument("run_dir", help="a Runware session folder under runs/ or pilot-runs/")
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            return cmd_plan(args)
        if args.command == "run":
            return cmd_run(args)
        if args.command == "collect":
            return cmd_collect(args)
        return cmd_stop(args)
    except LaunchError as error:
        say(f"error: {error}")
        return 1
    except _Signal as error:
        say(f"stopped by {error}")
        return 130


if __name__ == "__main__":
    sys.exit(main())
