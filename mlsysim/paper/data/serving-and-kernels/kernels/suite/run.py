"""Run part C's measurements on one GPU.

    python -m suite.run unit --unit gemm_square --pass 1 --device-key h100 --out RESULT.json
    python -m suite.run env --pass 1 --device-key h100 --out ENV.json
    python -m suite.run session --device-key h100 --out SESSION_DIR

Run from the kernels directory. `unit` measures one unit of plan.json in this
process. `env` reads the environment and runs the correctness checks. `session`
runs every pass: the env unit first, then each unit in its pass order, each in its
own process, as a Runware request does.

The GPU UUID is never written. Results carry sha256(salt + UUID)[:16], with the
salt read from the MLSYSIM_C_SALT environment variable.

--smoke runs three points per unit with tiny timing minimums, to test the path.
--device cpu exists for tests on a machine without a GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from importlib import metadata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import grid  # noqa: E402

# torch's profiler notes that CUDA graphs "do not work well with CUPTI teardown". Every point
# is profiled just before its graph capture, so CUPTI is set up once and kept for the process.
os.environ.setdefault("TEARDOWN_CUPTI", "0")

SCHEMA = "mlsysim-c-result/1"
MAX_RESULT_BYTES = 32 * 2**20
EXIT_ENV_FAILED = 2
SMOKE_TIMING = {"part_warmup_s": 0.0, "warmup_min_iters": 2, "warmup_min_s": 0.0, "timed_min_iters": 3,
                "timed_min_s": 0.0, "graph_launches": 4}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def uuid_hash(uuid: str) -> str:
    salt = os.environ.get("MLSYSIM_C_SALT", "")
    if not salt:
        raise SystemExit("MLSYSIM_C_SALT is not set. The launcher sets it so no raw GPU UUID is stored.")
    return hashlib.sha256((salt + uuid).encode()).hexdigest()[:16]


def packages() -> dict:
    wanted = ("torch", "triton", "nvidia-ml-py", "numpy")
    out = {}
    for dist in metadata.distributions():
        name = (dist.metadata.get("Name") or "").lower()
        if name in wanted or name.startswith(("nvidia-", "cuda-")):
            out[name] = dist.version
    return dict(sorted(out.items()))


def smoke_points(points: list[dict]) -> list[dict]:
    if len(points) <= 3:
        return points
    return [points[0], points[len(points) // 2], points[-1]]


class Gpu:
    """The device this process measures, read once."""

    def __init__(self, torch, device: str):
        self.torch = torch
        self.device = device
        if device == "cuda":
            if not torch.cuda.is_available():
                raise SystemExit("No CUDA device is visible to this process.")
            props = torch.cuda.get_device_properties(0)
            raw = str(props.uuid)
            self.uuid = raw if raw.startswith("GPU-") else f"GPU-{raw}"
            self.name = props.name
            self.total_memory = props.total_memory
            self.l2_bytes = props.L2_cache_size
            self.info = {"name": props.name, "capability": f"{props.major}.{props.minor}",
                         "sm_count": props.multi_processor_count, "total_memory_bytes": props.total_memory,
                         "l2_bytes": props.L2_cache_size, "arch_list": torch.cuda.get_arch_list()}
        else:
            self.uuid = "cpu"
            self.name = "cpu"
            self.total_memory = 8 * 2**30
            self.l2_bytes = 32 * 2**20
            self.info = {"name": "cpu", "machine": platform.machine(), "total_memory_bytes": self.total_memory,
                         "l2_bytes": self.l2_bytes}

    def identity(self) -> str:
        return uuid_hash(self.uuid)

    def nvml(self) -> dict:
        if self.device != "cuda":
            return {"nvml_ok": False, "nvml_error": "cpu device"}
        from suite import telemetry

        return telemetry.snapshot(self.uuid)


def env_record(torch, gpu: Gpu, plan: dict, device_key: str) -> dict:
    from suite.kernels import functional_checks, set_math_flags

    spec = plan["devices"][device_key]
    nvml = gpu.nvml()
    checks = functional_checks(torch, gpu.device, spec["fp8"] and gpu.device == "cuda")
    failures = []
    if gpu.device == "cuda":
        if gpu.name not in spec["names"]:
            failures.append(f"name {gpu.name!r} is not one of {spec['names']}")
        if gpu.total_memory < spec["min_memory_gib"] * 2**30:
            failures.append(f"memory {gpu.total_memory / 2**30:.1f} GiB is below {spec['min_memory_gib']} GiB")
        if not nvml.get("nvml_ok"):
            failures.append(f"NVML unavailable: {nvml.get('nvml_error')}")
        mig = nvml.get("mig_mode")
        if isinstance(mig, list) and mig and mig[0] == 1:
            failures.append("MIG is enabled")
    for name in ("bf16_gemm_ok", "fp8_gemm_ok", "sdpa_ok"):
        if name in checks and not checks[name]:
            failures.append(f"check {name} failed")
    return {"gpu": gpu.info, "torch": {"version": torch.__version__, "cuda": torch.version.cuda,
                                       "cudnn": torch.backends.cudnn.version() if gpu.device == "cuda" else None,
                                       "flags": set_math_flags(torch, None)},
            "packages": packages(), "python": sys.version.split()[0], "platform": platform.platform(),
            "nvml": nvml, "checks": checks, "ok": not failures, "failures": failures}


def part_warmup(torch, device: str, seconds: float) -> None:
    """Bring clocks up before a unit: a bf16 GEMM loop for `seconds`."""
    if device != "cuda" or seconds <= 0:
        return
    a = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        for _ in range(20):
            a @ a
        torch.cuda.synchronize()


def run_babelstream(plan: dict, smoke: bool) -> list[dict]:
    spec = plan["bandwidth"]["babelstream"]
    binary = os.environ.get("MLSYSIM_C_BABELSTREAM", "")
    pts = grid.points(plan, "babelstream", next(iter(plan["devices"])))
    by_size = {}
    for p in pts:
        by_size.setdefault(p["elements"], []).append(p)
    records = []
    sizes = sorted(by_size)[:1] if smoke else sorted(by_size)
    for elements in sizes:
        group = by_size[elements]
        t0 = time.monotonic_ns()
        if not binary or not os.path.exists(binary):
            for p in group:
                records.append({"id": p["id"], "error": "BabelStream binary not found (MLSYSIM_C_BABELSTREAM)"})
            continue
        argv = [binary, "--arraysize", str(elements), "--numtimes", str(3 if smoke else spec["numtimes"]), "--csv"]
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=600)
        rows = parse_babelstream_csv(proc.stdout)
        for p in group:
            row = rows.get(p["kernel"].lower())
            rec = {"id": p["id"], "t_start": t0, "t_end": time.monotonic_ns(), "mode": "babelstream"}
            if proc.returncode != 0 or row is None:
                rec["error"] = f"exit {proc.returncode}: {proc.stderr.strip()[-300:]}"
            else:
                rec.update(row)
            records.append(rec)
    return records


def parse_babelstream_csv(text: str) -> dict:
    """Rows of BabelStream's --csv output keyed by lower-case function name."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    header_at = next((i for i, line in enumerate(lines) if line.lower().startswith("function,")), None)
    if header_at is None:
        return {}
    header = [h.strip() for h in lines[header_at].split(",")]
    rows = {}
    for line in lines[header_at + 1:]:
        cells = [c.strip() for c in line.split(",")]
        if len(cells) != len(header):
            break
        row = dict(zip(header, cells, strict=True))
        out = {}
        for key in ("num_times", "n_elements", "sizeof"):
            if key in row:
                out[key] = int(row[key])
        for key in ("max_mbytes_per_sec", "min_runtime", "max_runtime", "avg_runtime"):
            if key in row:
                out[key] = float(row[key])
        rows[row["function"].lower()] = out
    return rows


def measure_unit(torch, gpu: Gpu, plan: dict, unit: str, device_key: str, smoke: bool) -> list[dict]:
    from suite.kernels import Builder
    from suite.timing import Timer

    timing = dict(plan["timing"])
    if smoke:
        timing.update(SMOKE_TIMING)
    timer = Timer(torch, gpu.device, timing)
    builder = Builder(torch, gpu.device, plan)
    compare = set(plan["timing"]["compare_points"])
    pts = grid.points(plan, unit, device_key)
    if smoke:
        pts = smoke_points(pts)
    records = []
    broken = None
    for point in pts:
        rec = {"id": point["id"]}
        if broken:
            rec["error"] = f"not run: the CUDA context failed earlier in this unit ({broken})"[:500]
            records.append(rec)
            continue
        copies = grid.copies_needed(point["operand_bytes"], gpu.l2_bytes, timing["cold_factor"], point["warm"])
        rec["copies"] = copies
        if smoke and gpu.device != "cuda" and point["operand_bytes"] * copies > 256 * 2**20:
            rec["skipped"] = "smoke run on cpu: operands over 256 MiB"
            records.append(rec)
            continue
        if not grid.fits(point["operand_bytes"], copies, gpu.total_memory, timing["memory_fraction"]):
            rec["skipped"] = f"memory: {point['operand_bytes'] * copies / 2**30:.2f} GiB over the limit"
            records.append(rec)
            continue
        rec["t_start"] = time.monotonic_ns()
        fn = tensors = context = None
        try:
            fn, tensors, context = builder.build(point, copies)
            rec.update(timer.measure(fn, copies, context=context, compare=point["id"] in compare))
        except Exception as error:
            rec["error"] = f"{type(error).__name__}: {error}"[:500]
        finally:
            del fn, tensors, context
            if gpu.device == "cuda":
                try:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                except Exception as error:  # a sticky CUDA error: keep what was measured, stop the unit
                    broken = f"{type(error).__name__}: {error}"[:200]
                    rec["error"] = (rec.get("error", "") + f" then synchronize failed: {broken}").strip()[:500]
            rec["t_end"] = time.monotonic_ns()
        records.append(rec)
    return records


def run_unit(args) -> int:
    import torch

    plan = grid.load_plan()
    if args.unit != "env" and args.unit not in plan["units"]:
        raise SystemExit(f"unknown unit {args.unit!r}")
    gpu = Gpu(torch, args.device)
    result = {"schema": SCHEMA, "unit": args.unit, "pass": args.pass_number, "device_key": args.device_key,
              "started_utc": _now(), "smoke": args.smoke, "gpu_hash_start": gpu.identity()}
    if args.unit == "env":
        result.update(env_record(torch, gpu, plan, args.device_key))
    else:
        from suite import telemetry
        from suite.kernels import set_math_flags

        result["nvml_start"] = gpu.nvml()
        sampler = None
        if gpu.device == "cuda":
            fd, path = tempfile.mkstemp(prefix="mlsysim-c-nvml-", suffix=".bin")
            os.close(fd)
            sampler = telemetry.Sampler(gpu.uuid, path, plan["telemetry"]["hz"]).start()
        wall0 = time.monotonic()
        try:
            set_math_flags(torch, None)
            part_warmup(torch, gpu.device, 0.0 if args.smoke else plan["timing"]["part_warmup_s"])
            if args.unit == "babelstream":
                result["points"] = run_babelstream(plan, args.smoke)
            else:
                result["points"] = measure_unit(torch, gpu, plan, args.unit, args.device_key, args.smoke)
        finally:
            result["wall_s"] = time.monotonic() - wall0
            if sampler is not None:
                rows = sampler.stop()
                result["telemetry"] = {"fields": list(telemetry.SAMPLE_FIELDS), "rows": len(rows),
                                       "error": sampler.error, "columns": {}}
                from suite.timing import encode_floats

                for j, field in enumerate(telemetry.SAMPLE_FIELDS):
                    column = [r[j] for r in rows]
                    if field == "t":  # keep monotonic seconds exact enough after float32: store offsets
                        base = column[0] if column else 0.0
                        result["telemetry"]["t0"] = base
                        column = [c - base for c in column]
                    result["telemetry"]["columns"][field] = encode_floats(column)
        result["nvml_end"] = gpu.nvml()
        result["monotonic_ns_at_end"] = time.monotonic_ns()
    result["gpu_hash_end"] = gpu.identity()
    result["finished_utc"] = _now()
    text = json.dumps(result, separators=(",", ":"), allow_nan=True)
    if len(text) > MAX_RESULT_BYTES:
        raise SystemExit(f"result is {len(text)} bytes, over the {MAX_RESULT_BYTES} byte cap")
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text)
    if args.unit == "env" and not result["ok"]:
        print("environment check failed: " + "; ".join(result["failures"]), file=sys.stderr)
        return EXIT_ENV_FAILED
    return 0


def unit_command(unit: str, pass_number: int, device_key: str, out: str, device: str, smoke: bool) -> list[str]:
    argv = [sys.executable, "-m", "suite.run", "unit" if unit != "env" else "env", "--pass", str(pass_number),
            "--device-key", device_key, "--out", out, "--device", device]
    if unit != "env":
        argv += ["--unit", unit]
    if smoke:
        argv.append("--smoke")
    return argv


def safe_name(unit: str) -> str:
    return unit.replace(":", "__")


def run_session(args) -> int:
    """Every pass of plan.json on this GPU, one process per unit, results under --out."""
    plan = grid.load_plan()
    passes = args.passes or plan["passes"]
    os.makedirs(args.out, exist_ok=True)
    log = {"schema": "mlsysim-c-session/1", "device_key": args.device_key, "started_utc": _now(),
           "smoke": args.smoke, "steps": []}
    log_path = os.path.join(args.out, "session.json")

    def save():
        with open(log_path, "w", encoding="utf-8") as handle:
            json.dump(log, handle, indent=1)

    code = 0
    for p in range(1, passes + 1):
        units = ["env"] + grid.pass_order(plan, p)
        if args.units:
            units = ["env"] + [u for u in units if u in args.units]
        pass_dir = os.path.join(args.out, f"pass{p}")
        os.makedirs(pass_dir, exist_ok=True)
        for index, unit in enumerate(units):
            out = os.path.join(pass_dir, f"{index:02d}_{safe_name(unit)}.json")
            t0 = time.monotonic()
            proc = subprocess.run(unit_command(unit, p, args.device_key, out, args.device, args.smoke),
                                  cwd=ROOT, capture_output=True, text=True)
            step = {"pass": p, "unit": unit, "file": os.path.relpath(out, args.out), "exit": proc.returncode,
                    "seconds": round(time.monotonic() - t0, 3), "stderr_tail": proc.stderr[-2000:]}
            log["steps"].append(step)
            save()
            if unit == "env" and proc.returncode != 0:
                log["stopped"] = f"environment check failed in pass {p}"
                code = EXIT_ENV_FAILED
                break
            if proc.returncode != 0:
                code = code or 1
        if code == EXIT_ENV_FAILED:
            break
    log["finished_utc"] = _now()
    log["exit"] = code
    save()
    return code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("unit", "env"):
        p = sub.add_parser(name)
        if name == "unit":
            p.add_argument("--unit", required=True)
        p.add_argument("--pass", dest="pass_number", type=int, required=True)
        p.add_argument("--device-key", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        p.add_argument("--smoke", action="store_true")
    s = sub.add_parser("session")
    s.add_argument("--device-key", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    s.add_argument("--passes", type=int, default=0)
    s.add_argument("--units", nargs="*", default=[])
    s.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "env":
        args.unit = "env"
    if args.command in ("unit", "env"):
        return run_unit(args)
    return run_session(args)


if __name__ == "__main__":
    sys.exit(main())
