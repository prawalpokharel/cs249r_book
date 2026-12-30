import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

KERNELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KERNELS))

from suite import run as suite_run  # noqa: E402
from suite.timing import decode_floats, encode_floats, summarize, thin  # noqa: E402

torch = pytest.importorskip("torch")

BABEL_CSV = """phase,n_elements,sizeof,max_mbytes_per_sec,runtime
Init,33554432,8,1000.0,0.5
Read,33554432,8,900.0,0.6
function,num_times,n_elements,sizeof,max_mbytes_per_sec,min_runtime,max_runtime,avg_runtime
Copy,100,33554432,8,3000000.0,0.000179,0.00019,0.000181
Mul,100,33554432,8,2990000.0,0.00018,0.00019,0.000182
Add,100,33554432,8,3100000.0,0.00026,0.00027,0.000262
Triad,100,33554432,8,3110000.0,0.00026,0.00027,0.000261
Dot,100,33554432,8,2800000.0,0.00019,0.0002,0.000195
"""


def test_encode_roundtrip_and_thin():
    values = [0.001 * i for i in range(5000)]
    back = decode_floats(encode_floats(values))
    assert len(back) == 5000 and abs(back[1234] - 1.234) < 1e-6
    kept = thin(values, 2000)
    assert len(kept) == 2000 and kept[0] == values[0] and kept[-1] == values[-1]
    s = summarize([3.0, 1.0, 2.0, 4.0])
    assert s["median_s"] == 2.5 and s["iters"] == 4


def test_parse_babelstream_csv_skips_phase_table():
    rows = suite_run.parse_babelstream_csv(BABEL_CSV)
    assert set(rows) == {"copy", "mul", "add", "triad", "dot"}
    assert rows["triad"]["min_runtime"] == 0.00026 and rows["copy"]["n_elements"] == 33554432


def test_uuid_hash_needs_salt(monkeypatch):
    monkeypatch.delenv("MLSYSIM_C_SALT", raising=False)
    with pytest.raises(SystemExit):
        suite_run.uuid_hash("GPU-1234")
    monkeypatch.setenv("MLSYSIM_C_SALT", "s")
    h = suite_run.uuid_hash("GPU-1234")
    assert len(h) == 16 and "1234" not in h


def _run(args, salt="unit-test-salt"):
    env = dict(os.environ, MLSYSIM_C_SALT=salt)
    return subprocess.run([sys.executable, "-m", "suite.run", *args], cwd=KERNELS, env=env, capture_output=True,
                          text=True, timeout=600)


def test_cpu_unit_writes_result_without_raw_uuid(tmp_path):
    out = tmp_path / "r.json"
    proc = _run(["unit", "--unit", "gemm_square", "--pass", "1", "--device-key", "h100", "--out", str(out),
                 "--device", "cpu", "--smoke"])
    assert proc.returncode == 0, proc.stderr
    result = json.loads(out.read_text())
    assert result["schema"] == suite_run.SCHEMA and result["unit"] == "gemm_square"
    assert result["gpu_hash_start"] == result["gpu_hash_end"]
    assert len(result["points"]) == 3
    measured = [p for p in result["points"] if "median_s" in p]
    assert measured and all(p["median_s"] > 0 for p in measured)
    assert all(p["mode"] == "cpu" for p in measured)


def test_cpu_session_runs_env_then_units(tmp_path):
    proc = _run(["session", "--device-key", "l4", "--out", str(tmp_path), "--device", "cpu", "--smoke",
                 "--passes", "2", "--units", "gemm_square", "attention_decode"])
    assert proc.returncode == 0, proc.stderr
    log = json.loads((tmp_path / "session.json").read_text())
    import grid

    plan = grid.load_plan()
    wanted = []
    for p in (1, 2):
        wanted += ["env"] + [u for u in grid.pass_order(plan, p) if u in ("gemm_square", "attention_decode")]
    assert [s["unit"] for s in log["steps"]] == wanted
    env = json.loads(next((tmp_path / "pass1").glob("00_env.json")).read_text())
    assert env["ok"] and env["checks"]["bf16_gemm_ok"] and env["checks"]["sdpa_ok"]
    assert all(s["exit"] == 0 for s in log["steps"])
    assert log["exit"] == 0


def test_unit_command_keeps_salt_off_argv():
    argv = suite_run.unit_command("gemm_square", 1, "h100", "/x.json", "cuda", False)
    assert "MLSYSIM_C_SALT" not in " ".join(argv)
    assert argv[3:5] == ["unit", "--pass"] and argv[-2:] == ["--unit", "gemm_square"]
