"""What both launchers share: the salt, run folders, and whether a session counts.

A session counts as an instance when:
- every env unit passed its checks,
- every result file reports the same GPU hash at its start and end, and
- that hash differs from every counted session of the same device.

A session with two hashes is voided, because its requests did not all run on one
GPU. A session whose GPU repeats an earlier counted one is kept on disk but not
counted. PLAN-C.md allows one extra session per device for either case.

Standard library only.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS_DIR = Path(os.environ.get("MLSYSIM_C_RUNS", HERE / "runs"))
PILOT_DIR = Path(os.environ.get("MLSYSIM_C_PILOT_RUNS", HERE / "pilot-runs"))
SALT_PATH = Path(os.environ.get("MLSYSIM_C_SALT_FILE", Path.home() / ".mlsysim-c" / "salt"))
RECORD = "launch.json"


def salt() -> str:
    """The study's private salt for GPU hashes. Created once, mode 600, never inside the repo."""
    if SALT_PATH.exists():
        return SALT_PATH.read_text().strip()
    SALT_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    value = secrets.token_hex(16)
    fd = os.open(SALT_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(value + "\n")
    return value


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def new_run_dir(provider: str, device: str, pilot: bool = False) -> Path:
    base = PILOT_DIR if pilot else RUNS_DIR
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for n in range(1, 100):
        path = base / f"{provider}-{device}-{stamp}-{n}"
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            continue
    raise RuntimeError("could not create a run folder")


def write_record(run_dir: Path, record: dict) -> None:
    tmp = run_dir / (RECORD + ".tmp")
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    tmp.replace(run_dir / RECORD)


def read_record(run_dir: Path) -> dict:
    path = run_dir / RECORD
    return json.loads(path.read_text()) if path.exists() else {}


def records(base: Path | None = None) -> list[tuple[Path, dict]]:
    base = base or RUNS_DIR
    if not base.exists():
        return []
    out = []
    for path in sorted(p for p in base.iterdir() if p.is_dir()):
        rec = read_record(path)
        if rec:
            out.append((path, rec))
    return out


def counted_hashes(device: str, base: Path | None = None, exclude: Path | None = None) -> dict[str, str]:
    return {rec["gpu_hash"]: path.name for path, rec in records(base)
            if rec.get("device") == device and rec.get("status") == "counted" and rec.get("gpu_hash")
            and path != exclude}


def result_files(run_dir: Path) -> list[Path]:
    return sorted(run_dir.glob("pass*/*.json"))


def session_verdict(run_dir: Path, device: str, passes: int, units: list[str], base: Path | None = None) -> dict:
    """Decide whether a finished session counts. Reads only the result files."""
    hashes, problems, seen_units = set(), [], set()
    for path in result_files(run_dir):
        try:
            result = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            problems.append(f"{path.name}: unreadable ({error})")
            continue
        if result.get("device_key") != device:
            problems.append(f"{path.name}: device {result.get('device_key')!r}")
        for key in ("gpu_hash_start", "gpu_hash_end"):
            if result.get(key):
                hashes.add(result[key])
        if result.get("unit") == "env" and not result.get("ok"):
            problems.append(f"{path.name}: env check failed: {result.get('failures')}")
        seen_units.add((result.get("pass"), result.get("unit")))
    missing = [(p, u) for p in range(1, passes + 1) for u in ["env", *units] if (p, u) not in seen_units]
    if missing:
        problems.append(f"{len(missing)} results missing, first {missing[0]}")
    if len(hashes) != 1:
        return {"status": "voided", "reason": f"{len(hashes)} GPU hashes in one session", "gpu_hash": None,
                "problems": problems}
    gpu_hash = hashes.pop()
    if problems:
        return {"status": "voided", "reason": problems[0], "gpu_hash": gpu_hash, "problems": problems}
    earlier = counted_hashes(device, base, exclude=run_dir)
    if gpu_hash in earlier:
        return {"status": "repeat", "reason": f"same GPU as {earlier[gpu_hash]}", "gpu_hash": gpu_hash,
                "problems": []}
    return {"status": "counted", "reason": "", "gpu_hash": gpu_hash, "problems": []}


def sessions_needed(plan: dict, provider: str, base: Path | None = None) -> list[dict]:
    """Sessions still to run for one provider.

    Each device may use its planned sessions (over every provider) plus
    plan["extra_sessions_per_device"] more. A voided or repeated session uses one. A Runware
    session that never got a GPU (status no_gpu) measured nothing and uses none.
    """
    done = [r for _, r in records(base)]
    budget = {}
    for spec in plan["sessions"]:
        budget[spec["device"]] = budget.get(spec["device"], plan["extra_sessions_per_device"]) + spec["count"]
    for rec in done:
        if rec.get("device") in budget and rec.get("status") in ("counted", "voided", "repeat"):
            budget[rec["device"]] -= 1
    out = []
    for spec in plan["sessions"]:
        cloud = spec.get("cloud")
        mine = [r for r in done if r.get("device") == spec["device"] and r.get("provider") == spec["provider"]
                and r.get("cloud") == cloud]
        counted = sum(1 for r in mine if r.get("status") == "counted")
        to_run = max(0, min(spec["count"] - counted, budget[spec["device"]]))
        budget[spec["device"]] -= to_run
        if spec["provider"] == provider:
            out.append({"device": spec["device"], "cloud": cloud, "planned": spec["count"], "counted": counted,
                        "to_run": to_run})
    return out
