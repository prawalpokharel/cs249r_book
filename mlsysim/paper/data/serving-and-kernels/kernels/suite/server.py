"""HTTP server for the Runware container app.

    python -m suite.server            (from the kernels directory, port from PORT)

Routes:
- GET /ready and GET /health answer 200 at once. Nothing loads at startup, and
  this module imports no torch and makes no CUDA or NVML call, so the worker's
  first checkpoint has no GPU state.
- POST /run takes {"unit", "pass", "device_key", "salt", "smoke"}. It runs one
  unit of plan.json (or the env unit) in a fresh process with the suite's own
  command line, waits for it, and answers {"exit", "stderr_tail", "result"}.
  A result file that is not strict JSON (it has NaN or Infinity) comes back as
  "result_text", its exact text, with "result" null.

The salt reaches the measuring process only through MLSYSIM_C_SALT in its
environment, never on its command line. A worker runs one task at a time, and
the server enforces that too: a second concurrent POST /run gets 409.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import grid  # noqa: E402

# suite.run imports torch only inside its functions, so this import loads none.
from suite.run import unit_command  # noqa: E402

MAX_RESPONSE_BYTES = 32 * 2**20
MAX_BODY_BYTES = 64 * 2**10
# Runware waits requestSeconds (900) plus 30 s for an answer. A unit still running
# after this many seconds is killed, so the answer says why and the worker is free.
UNIT_TIMEOUT_S = float(os.environ.get("MLSYSIM_C_UNIT_TIMEOUT_S", "870"))
STDERR_TAIL = 4000
SALT_PATTERN = re.compile(r"^[0-9a-f]{16,128}$")
FIELDS = {"unit", "pass", "device_key", "salt", "smoke"}

_busy = threading.Lock()


class BadRequest(ValueError):
    pass


def validate(body: object, plan: dict) -> dict:
    """The checked request, or BadRequest naming the first problem."""
    if not isinstance(body, dict):
        raise BadRequest("the body must be a JSON object")
    extra = set(body) - FIELDS
    if extra:
        raise BadRequest(f"unknown fields: {sorted(extra)}")
    for name in ("unit", "pass", "device_key", "salt"):
        if name not in body:
            raise BadRequest(f"missing field {name!r}")
    unit, pass_number, device_key, salt = body["unit"], body["pass"], body["device_key"], body["salt"]
    smoke = body.get("smoke", False)
    if not isinstance(unit, str) or (unit != "env" and unit not in plan["units"]):
        raise BadRequest(f"unknown unit {unit!r}")
    if isinstance(pass_number, bool) or not isinstance(pass_number, int) or not 1 <= pass_number <= plan["passes"]:
        raise BadRequest(f"pass must be an integer from 1 to {plan['passes']}")
    if not isinstance(device_key, str) or device_key not in plan["devices"]:
        raise BadRequest(f"unknown device {device_key!r}")
    if not isinstance(salt, str) or not SALT_PATTERN.match(salt):
        raise BadRequest("salt must be 16 to 128 lower-case hex characters")
    if not isinstance(smoke, bool):
        raise BadRequest("smoke must be true or false")
    return {"unit": unit, "pass": pass_number, "device_key": device_key, "salt": salt, "smoke": smoke}


def strict_json(text: str):
    """The parsed result when it is strict JSON, else None."""
    try:
        value = json.loads(text)
        json.dumps(value, allow_nan=False)
        return value
    except ValueError:
        return None


def run_child(argv: list[str], cwd: str, env: dict, timeout: float) -> tuple[object, str]:
    """Run argv in its own process group. Returns (exit code or "timeout", stderr text).

    On timeout the whole group is killed, so a telemetry sampler or BabelStream
    child of the unit cannot keep the GPU busy for the next request.
    """
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, start_new_session=True)
    try:
        _, err = proc.communicate(timeout=timeout)
        code, text = proc.returncode, err.decode(errors="replace")
    except subprocess.TimeoutExpired:
        _kill_group(proc.pid)
        _, err = proc.communicate()
        code, text = "timeout", f"killed after {timeout:g} s\n" + err.decode(errors="replace")
    _kill_group(proc.pid)  # anything the unit left running
    return code, text


def _kill_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_request(req: dict, runner=run_child, device: str = "cuda") -> dict:
    """Run one unit in its own process and return the answer body."""
    work = tempfile.mkdtemp(prefix="mlsysim-c-run-")
    out = os.path.join(work, "result.json")
    argv = unit_command(req["unit"], req["pass"], req["device_key"], out, device, req["smoke"])
    env = dict(os.environ, MLSYSIM_C_SALT=req["salt"])
    code, err = runner(argv, ROOT, env, UNIT_TIMEOUT_S)
    answer = {"unit": req["unit"], "pass": req["pass"], "exit": code, "stderr_tail": (err or "")[-STDERR_TAIL:],
              "result": None}
    try:
        if os.path.exists(out):
            size = os.path.getsize(out)
            if size > MAX_RESPONSE_BYTES:
                answer["error"] = f"result file is {size} bytes, too large to return"
            else:
                with open(out, encoding="utf-8") as handle:
                    text = handle.read()
                answer["result"] = strict_json(text)
                if answer["result"] is None:
                    # NaN or Infinity is not JSON, so the file goes back as its exact text.
                    answer["result_text"] = text
    finally:
        for name in os.listdir(work):
            os.remove(os.path.join(work, name))
        os.rmdir(work)
    return answer


def encode_answer(body: dict) -> bytes:
    """Strict JSON under MAX_RESPONSE_BYTES. An answer over the cap drops its result and says so."""
    data = json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
    if len(data) > MAX_RESPONSE_BYTES:
        body = dict(body, result=None, result_text=None, error=f"answer is {len(data)} bytes, over the cap")
        data = json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
    return data


class Handler(BaseHTTPRequestHandler):
    server_version = "mlsysim-c/1"
    plan = None
    runner = staticmethod(run_child)
    device = "cuda"

    def log_message(self, fmt, *args):  # request lines only, never bodies
        sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    def _send(self, status: int, body: dict) -> None:
        data = encode_answer(body)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        if self.path in ("/ready", "/health"):
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path != "/run":
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send(400, {"error": "missing or oversized body"})
            return
        try:
            req = validate(json.loads(self.rfile.read(length)), self.plan)
        except (BadRequest, json.JSONDecodeError) as error:
            self._send(400, {"error": str(error)})
            return
        if not _busy.acquire(blocking=False):
            self._send(409, {"error": "busy: this worker is already running a unit"})
            return
        try:
            self._send(200, run_request(req, self.runner, self.device))
        finally:
            _busy.release()


def make_server(port: int, plan: dict | None = None, runner=None, device: str = "cuda",
                host: str = "0.0.0.0") -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"plan": plan or grid.load_plan(), "device": device})
    if runner is not None:
        handler.runner = staticmethod(runner)
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def main() -> int:
    port = int(os.environ.get("PORT", "8080"))
    server = make_server(port)
    sys.stderr.write(f"mlsysim-c server on port {port}\n")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
