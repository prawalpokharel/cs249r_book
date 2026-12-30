"""Tests for suite/server.py, the Runware container's HTTP server. No GPU and no network beyond 127.0.0.1."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import time

import pytest

KERNELS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if KERNELS not in sys.path:
    sys.path.insert(0, KERNELS)

import grid  # noqa: E402
from suite import server  # noqa: E402

PLAN = grid.load_plan()
SALT = "0123456789abcdef0123456789abcdef"


def good(**changes) -> dict:
    body = {"unit": "gemm_square", "pass": 1, "device_key": "h100", "salt": SALT, "smoke": False}
    body.update(changes)
    return body


def out_path(argv: list[str]) -> str:
    return argv[argv.index("--out") + 1]


# ------------------------------------------------------------ validation
def test_validate_accepts_every_unit_and_env():
    for unit in ["env", *PLAN["units"]]:
        assert server.validate(good(unit=unit), PLAN)["unit"] == unit
    body = good()
    del body["smoke"]
    assert server.validate(body, PLAN)["smoke"] is False


@pytest.mark.parametrize("body", [
    [],
    "text",
    good(extra=1),
    {k: v for k, v in good().items() if k != "salt"},
    {k: v for k, v in good().items() if k != "unit"},
    good(unit="nope"),
    good(unit=3),
    good(**{"pass": 0}),
    good(**{"pass": PLAN["passes"] + 1}),
    good(**{"pass": True}),
    good(**{"pass": "1"}),
    good(device_key="tpu"),
    good(salt="ABCDEF0123456789"),
    good(salt="abc"),
    good(salt="0123456789abcdef; rm -rf /"),
    good(smoke="yes"),
])
def test_validate_rejects(body):
    with pytest.raises(server.BadRequest):
        server.validate(body, PLAN)


# ------------------------------------------------------------ one request
class FakeRunner:
    """Stands in for run_child: records the call and writes a result file."""

    def __init__(self, text: str | None = None, code=0, err="tail"):
        self.text, self.code, self.err = text, code, err
        self.calls = []

    def __call__(self, argv, cwd, env, timeout):
        self.calls.append({"argv": list(argv), "cwd": cwd, "env": dict(env), "timeout": timeout})
        if self.text is not None:
            with open(out_path(argv), "w", encoding="utf-8") as handle:
                handle.write(self.text)
        return self.code, self.err


def test_salt_reaches_env_and_never_argv():
    runner = FakeRunner(json.dumps({"unit": "gemm_square", "gpu_hash_start": "aa"}))
    answer = server.run_request(server.validate(good(), PLAN), runner, device="cpu")
    call = runner.calls[0]
    assert all(SALT not in part for part in call["argv"])
    assert call["env"]["MLSYSIM_C_SALT"] == SALT
    assert call["cwd"] == server.ROOT
    assert call["argv"][1:4] == ["-m", "suite.run", "unit"]
    assert call["argv"][call["argv"].index("--unit") + 1] == "gemm_square"
    assert call["argv"][call["argv"].index("--device") + 1] == "cpu"
    assert answer == {"unit": "gemm_square", "pass": 1, "exit": 0, "stderr_tail": "tail",
                      "result": {"unit": "gemm_square", "gpu_hash_start": "aa"}}
    assert not os.path.exists(os.path.dirname(out_path(call["argv"])))  # scratch folder removed


def test_env_unit_uses_env_subcommand_and_smoke_flag():
    runner = FakeRunner("{}", code=2)
    answer = server.run_request(server.validate(good(unit="env", smoke=True), PLAN), runner)
    argv = runner.calls[0]["argv"]
    assert argv[3] == "env" and "--unit" not in argv and argv[-1] == "--smoke"
    assert answer["exit"] == 2


def test_nan_result_comes_back_as_exact_text():
    text = '{"unit":"bandwidth","x":NaN}'
    answer = server.run_request(server.validate(good(unit="bandwidth"), PLAN), FakeRunner(text))
    assert answer["result"] is None and answer["result_text"] == text
    json.loads(server.encode_answer(answer))  # strict JSON on the wire


def test_missing_result_file_and_timeout():
    answer = server.run_request(server.validate(good(), PLAN), FakeRunner(None, code="timeout", err="killed"))
    assert answer["exit"] == "timeout" and answer["result"] is None


def test_answer_over_cap_drops_result(monkeypatch):
    monkeypatch.setattr(server, "MAX_RESPONSE_BYTES", 200)
    data = server.encode_answer({"exit": 0, "stderr_tail": "", "result": {"x": "y" * 500}})
    body = json.loads(data)
    assert len(data) <= 200 and body["result"] is None and "over the cap" in body["error"]


def test_run_child_kills_the_group_on_timeout():
    t0 = time.monotonic()
    code, err = server.run_child([sys.executable, "-c", "import time; time.sleep(30)"], server.ROOT,
                                 dict(os.environ), 0.5)
    assert code == "timeout" and "killed after" in err
    assert time.monotonic() - t0 < 10


def test_run_child_returns_exit_code_and_stderr():
    code, err = server.run_child([sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"],
                                 server.ROOT, dict(os.environ), 30)
    assert code == 3 and err == "boom"


def test_server_import_loads_no_torch():
    probe = "import sys, suite.server; print('torch' in sys.modules, 'pynvml' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", probe], cwd=KERNELS, capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


# ------------------------------------------------------------ HTTP and the busy rule
@pytest.fixture
def live_server():
    gate, started = threading.Event(), threading.Event()

    def runner(argv, cwd, env, timeout):
        started.set()
        gate.wait(10)
        with open(out_path(argv), "w", encoding="utf-8") as handle:
            handle.write('{"ok":true}')
        return 0, ""

    httpd = server.make_server(0, PLAN, runner=runner, device="cpu", host="127.0.0.1")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1], gate, started
    gate.set()
    httpd.shutdown()
    httpd.server_close()


def request(port, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    data = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, body=data, headers={"Content-Type": "application/json"} if data else {})
    resp = conn.getresponse()
    out = resp.status, json.loads(resp.read())
    conn.close()
    return out


def test_probes_and_unknown_paths(live_server):
    port, _, _ = live_server
    assert request(port, "GET", "/ready") == (200, {"ok": True})
    assert request(port, "GET", "/health") == (200, {"ok": True})
    assert request(port, "GET", "/nope")[0] == 404
    assert request(port, "POST", "/other", good())[0] == 404
    status, body = request(port, "POST", "/run", good(unit="nope"))
    assert status == 400 and "unknown unit" in body["error"]


def test_second_concurrent_request_is_refused(live_server):
    port, gate, started = live_server
    first = {}
    worker = threading.Thread(target=lambda: first.update(answer=request(port, "POST", "/run", good())))
    worker.start()
    assert started.wait(10)
    status, body = request(port, "POST", "/run", good(unit="bandwidth"))
    assert status == 409 and "busy" in body["error"]
    assert request(port, "GET", "/ready")[0] == 200  # probes still answer while a unit runs
    gate.set()
    worker.join(10)
    status, body = first["answer"]
    assert status == 200 and body["result"] == {"ok": True} and body["exit"] == 0
    started.clear()
    assert request(port, "POST", "/run", good(unit="bandwidth"))[0] == 200  # free again
