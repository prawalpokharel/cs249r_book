import json
import os
import stat
import sys
from pathlib import Path

import pytest

KERNELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KERNELS))

import grid  # noqa: E402
import launchlib  # noqa: E402
import v4  # noqa: E402

PLAN = grid.load_plan()


def test_salt_is_private_and_stable(tmp_path, monkeypatch):
    path = tmp_path / "secret" / "salt"
    monkeypatch.setattr(launchlib, "SALT_PATH", path)
    first = launchlib.salt()
    assert len(first) == 32 and launchlib.salt() == first
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def write_session(run: Path, device="h100", hashes=("aa", "aa"), env_ok=True, units=("bandwidth",), passes=1):
    for p in range(1, passes + 1):
        d = run / f"pass{p}"
        d.mkdir(parents=True)
        (d / "00_env.json").write_text(json.dumps({"unit": "env", "pass": p, "device_key": device, "ok": env_ok,
                                                   "failures": [] if env_ok else ["x"],
                                                   "gpu_hash_start": hashes[0], "gpu_hash_end": hashes[0]}))
        for i, unit in enumerate(units, start=1):
            (d / f"{i:02d}_{unit}.json").write_text(json.dumps({"unit": unit, "pass": p, "device_key": device,
                                                                "gpu_hash_start": hashes[-1],
                                                                "gpu_hash_end": hashes[-1]}))


def test_session_verdicts(tmp_path):
    runs = tmp_path / "runs"
    good = runs / "good"
    write_session(good)
    v = launchlib.session_verdict(good, "h100", 1, ["bandwidth"], base=runs)
    assert v["status"] == "counted" and v["gpu_hash"] == "aa"
    launchlib.write_record(good, {"device": "h100", "status": "counted", "gpu_hash": "aa"})

    again = runs / "again"
    write_session(again)
    assert launchlib.session_verdict(again, "h100", 1, ["bandwidth"], base=runs)["status"] == "repeat"

    mixed = runs / "mixed"
    write_session(mixed, hashes=("aa", "bb"))
    assert launchlib.session_verdict(mixed, "h100", 1, ["bandwidth"], base=runs)["status"] == "voided"

    bad_env = runs / "badenv"
    write_session(bad_env, hashes=("cc", "cc"), env_ok=False)
    assert launchlib.session_verdict(bad_env, "h100", 1, ["bandwidth"], base=runs)["status"] == "voided"

    short = runs / "short"
    write_session(short, hashes=("dd", "dd"))
    assert launchlib.session_verdict(short, "h100", 2, ["bandwidth"], base=runs)["status"] == "voided"


def test_sessions_needed_spends_the_extra_once(tmp_path):
    plan = {"extra_sessions_per_device": 1, "sessions": [
        {"device": "h200", "provider": "runpod", "cloud": cloud, "count": n}
        for cloud, n in (("SECURE", 4), ("COMMUNITY", 1))]}
    runs = tmp_path / "runs"
    need = {(r["device"], r["cloud"]): r["to_run"] for r in launchlib.sessions_needed(plan, "runpod", base=runs)}
    assert need[("h200", "SECURE")] == 4 and need[("h200", "COMMUNITY")] == 1
    for i, status in enumerate(["counted", "voided", "counted"]):
        d = runs / f"r{i}"
        d.mkdir(parents=True)
        launchlib.write_record(d, {"device": "h200", "provider": "runpod", "cloud": "SECURE", "status": status})
    need = {(r["device"], r["cloud"]): r["to_run"] for r in launchlib.sessions_needed(plan, "runpod", base=runs)}
    # 5 planned + 1 extra = 6 attempts, 3 used, 2 counted on SECURE
    assert need[("h200", "SECURE")] == 2 and need[("h200", "COMMUNITY")] == 1
    d = runs / "r9"
    d.mkdir()
    launchlib.write_record(d, {"device": "h200", "provider": "runpod", "cloud": "SECURE", "status": "repeat"})
    need = {(r["device"], r["cloud"]): r["to_run"] for r in launchlib.sessions_needed(plan, "runpod", base=runs)}
    assert need[("h200", "SECURE")] == 2 and need[("h200", "COMMUNITY")] == 0


def test_v4_freeze_check_detects_a_change(tmp_path):
    (tmp_path / "study").mkdir()
    snap = tmp_path / "snapshots" / "s1-20261219"
    snap.mkdir(parents=True)
    (tmp_path / "study" / "plan.json").write_text("{}")
    (snap / "a.json").write_text("[]")
    manifest = {"files": [{"name": "a", "sha256": v4.sha256(snap / "a.json")}]}
    (snap / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "study" / "FREEZE.sha256").write_text(
        f"{v4.sha256(tmp_path / 'study' / 'plan.json')}  study/plan.json\n"
        f"{v4.sha256(snap / 'manifest.json')}  snapshots/s1-20261219/manifest.json\n")
    v4.check_freeze(tmp_path)
    (tmp_path / "study" / "plan.json").write_text("{ }")
    with pytest.raises(SystemExit):
        v4.check_freeze(tmp_path)


def test_v4_freeze_check_passes_on_the_real_study():
    v4.check_freeze()
