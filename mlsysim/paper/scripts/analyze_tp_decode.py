#!/usr/bin/env python3
"""Analyze the tensor-parallel decode runs in paper/data/gpu-tp-decode/ exactly as README.md declares.

Standard library only (no mlsysim): the MLSys·im side of every comparison is the
committed ``predictions.csv``, written before any run.

    python paper/scripts/analyze_tp_decode.py            # write the summary CSVs
    python paper/scripts/analyze_tp_decode.py --check    # fail if a committed summary is stale

Reads ``runs/*/manifest.json`` and each run's ``trials.jsonl`` (the trials are kept
in the raw-data repository; copy them into ``runs/`` to rerun). A run is used only
if it was measured under the committed plan, its trials file matches the hash in
its manifest, and every GPU it reports matches the plan. Writes:

* ``summary.csv``: one row per configuration, measured against the predictions (Q3);
* ``tp_scaling.csv``: Q1 per (device, model, batch) of the default arm and floor,
  with a verdict per run, plus the descriptive fit ITL = H + C(k) + S/k;
* ``overhead.csv``: Q2 (from the kernel traces and from the benchmark) and Q6;
* ``collectives.csv``: the AllReduce benchmark against the ring prediction;
* ``energy_choice.csv``: Q4;
* ``profile.csv``: the kernel-category breakdown (Q5);
* ``consistency.csv``: TP = 1 against the earlier single-GPU test, and run checks.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpu_energy_protocol as protocol  # noqa: E402

DATA = HERE.parent / "data" / "gpu-tp-decode"
MANIFEST_SCHEMA = "mlsysim-tp-decode-manifest/1"
RECORD_SCHEMA = "mlsysim-tp-decode-trial/1"
MIN_GOOD_TRIALS = 4
RUN_SPREAD_FLAG = 0.05
FIT_TOLERANCE = 0.05
BOOTSTRAP = 2000
# Profile shares of host time are used only when the profiled step is within this of the timed one.
PROFILE_FIDELITY = 0.10
# NVML clock-event reasons that slow the GPU: SW power cap, HW slowdown, SW and HW thermal, HW power brake.
SLOWDOWN_MASK = 0x4 | 0x8 | 0x20 | 0x40 | 0x80
OUTPUTS = ("summary.csv", "tp_scaling.csv", "overhead.csv", "collectives.csv", "energy_choice.csv",
           "profile.csv", "consistency.csv")


# --------------------------------------------------------------------------- loading


def load_runs(root: Path, plan: dict, plan_sha: str) -> tuple[list[dict], list[tuple[str, list[str]]]]:
    """Verified runs as {"name", "manifest", "trials"}; and (name, problems) for every excluded run."""
    used, excluded = [], []
    runs_dir = root / "runs"
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()) if runs_dir.exists() else []:
        problems = run_problems(run_dir, plan, plan_sha)
        if problems:
            excluded.append((run_dir.name, problems))
            continue
        used.append({"name": run_dir.name, "manifest": json.loads((run_dir / "manifest.json").read_text()),
                     "trials": protocol.read_trials(run_dir / protocol.TRIALS_FILE)})
    return used, excluded


def run_problems(run_dir: Path, plan: dict, plan_sha: str) -> list[str]:
    path = run_dir / "manifest.json"
    if not path.exists():
        return ["manifest.json missing"]
    manifest = json.loads(path.read_text())
    problems = []
    if manifest.get("schema") != MANIFEST_SCHEMA:
        problems.append(f"schema must be {MANIFEST_SCHEMA!r}")
    if manifest.get("plan_sha256") != plan_sha:
        problems.append("measured under a different plan (plan_sha256 mismatch)")
    if manifest.get("aborted"):
        problems.append("the runner refused to measure: " + "; ".join(manifest["aborted"]))
    device = plan["devices"].get(manifest.get("device_key"))
    if device is None:
        return problems + [f"unknown device_key {manifest.get('device_key')!r}"]
    gpus = manifest.get("gpus", [])
    if len(gpus) != device["gpus"]:
        problems.append(f"{len(gpus)} GPUs recorded, the plan expects {device['gpus']}")
    for i, gpu in enumerate(gpus):
        problems += [f"GPU {i}: {p}" for p in protocol.device_problems(gpu, device["expected_name"])]
    extra = sorted(p.name for p in run_dir.iterdir()
                   if p.name not in ("manifest.json", protocol.TRIALS_FILE) and not p.name.startswith("."))
    problems += [f"{name} is not part of the run" for name in extra]
    trials_path = run_dir / protocol.TRIALS_FILE
    if not trials_path.exists():
        return problems + [f"{protocol.TRIALS_FILE} missing (it is kept in the raw-data repository)"]
    if protocol.sha256_file(trials_path) != manifest.get("trials_sha256"):
        return problems + [f"{protocol.TRIALS_FILE} does not match its recorded sha256"]
    records = protocol.read_trials(trials_path)
    entries = manifest.get("trials", [])
    if len(records) != len(entries):
        problems.append(f"{len(records)} trials in the file, {len(entries)} in the manifest")
    ids = {c["id"]: c for c in plan["configs"]}
    uuids = {g.get("uuid") for g in gpus}
    for entry, record in zip(entries, records):
        name = f"line {entry['line']} ({record.get('config_id')} trial {record.get('trial')})"
        if any(entry[k] != record.get(k) for k in ("config_id", "trial", "warmup", "status")):
            problems.append(f"{name} differs from its manifest entry")
        if record.get("schema") != RECORD_SCHEMA:
            problems.append(f"{name}: schema must be {RECORD_SCHEMA!r}")
        config = ids.get(record.get("config_id"))
        if config is None or config["device"] != manifest["device_key"] or config["workload"] != manifest.get("workload"):
            problems.append(f"{name}: not a configuration of this run's device and model")
        elif record.get("status") == "ok" and not set(record.get("gpu_uuids", [])) <= uuids:
            problems.append(f"{name}: measured on a GPU the manifest does not list")
    return problems


# --------------------------------------------------------------------------- per trial


def _phase(record: dict, name: str) -> dict:
    phase = record["phases"][name]
    seconds = phase["t1"] - phase["t0"]
    if seconds <= 0:
        raise ValueError(f"{record['config_id']} trial {record['trial']}: {name} has no duration")
    joules = sum(protocol.counter_delta_mj(a, b) for a, b in zip(phase["energy_mj_start"], phase["energy_mj_end"]))
    return {"seconds": seconds, "energy_j": joules / 1000.0, "units": phase.get("units", 1)}


def trial_decode(record: dict, config: dict) -> dict:
    """One decode step from (generation - one-token generation) / (output_tokens - 1), over all engine GPUs."""
    prefill, generate = _phase(record, "prefill"), _phase(record, "generate")
    idle = _phase(record, "idle")
    steps = (config["output_tokens"] - 1) * generate["units"]
    seconds = generate["seconds"] - prefill["seconds"] / prefill["units"] * generate["units"]
    joules = generate["energy_j"] - prefill["energy_j"] / prefill["units"] * generate["units"]
    if seconds <= 0 or joules <= 0:
        raise ValueError(f"{record['config_id']} trial {record['trial']}: generation does not outlast its prefill")
    k = len(record["phases"]["generate"]["energy_mj_start"])
    slowed = any(s["clock_event_reasons"] & SLOWDOWN_MASK for p in record["phases"].values()
                 for s in p.get("state_start", []) + p.get("state_end", []))
    return {"step_ms": seconds / steps * 1000.0, "step_j": joules / steps, "gpus": k,
            "power_w_per_gpu": joules / seconds / k, "idle_w_per_gpu": idle["energy_j"] / idle["seconds"] / k,
            "request_itl_ms": record["phases"]["generate"].get("request_itl_ms"), "slowed": slowed}


def good_trials(run: dict, config: dict) -> list[dict]:
    out = []
    for record in run["trials"]:
        if record["config_id"] != config["id"] or record["warmup"] or record["status"] != "ok":
            continue
        if record.get("preemptions") not in (0, None):
            continue
        out.append(trial_decode(record, config))
    return out


# --------------------------------------------------------------------------- statistics


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def fit_proportional(floor: list[float], itl: list[float]) -> tuple[float, float]:
    """ITL = floor / f by least squares on relative error, with f <= 1; returns (f, max relative error)."""
    ratios = [p / y for p, y in zip(floor, itl)]
    g = max(1.0, sum(ratios) / sum(r * r for r in ratios))  # g = 1/f; f > 1 would beat peak bandwidth
    return 1.0 / g, max(abs(g * p / y - 1) for p, y in zip(floor, itl))


def _relative_ls(columns: list[list[float]], y: list[float]) -> list[float]:
    """Least squares of y on the columns, each row weighted by 1/y (relative error); two columns."""
    (a1, a2) = [[v / t for v, t in zip(col, y)] for col in columns]
    b = [1.0] * len(y)
    s11, s12, s22 = sum(u * u for u in a1), sum(u * v for u, v in zip(a1, a2)), sum(v * v for v in a2)
    t1, t2 = sum(u * w for u, w in zip(a1, b)), sum(v * w for v, w in zip(a2, b))
    det = s11 * s22 - s12 * s12
    return [(t1 * s22 - t2 * s12) / det, (s11 * t2 - s12 * t1) / det]


def fit_fixed(floor: list[float], itl: list[float]) -> tuple[float, float, float]:
    """ITL = a + floor / f by least squares on relative error, with f <= 1; returns (a, f, max relative error)."""
    a, g = _relative_ls([[1.0] * len(itl), floor], itl)
    if g < 1.0:  # refit a with f = 1
        g = 1.0
        weights = [1.0 / (y * y) for y in itl]
        a = sum(w * (y - p) for w, y, p in zip(weights, itl, floor)) / sum(weights)
    return a, 1.0 / g, max(abs((a + g * p) / y - 1) for p, y in zip(floor, itl))


def fit_mechanistic(tp: list[int], collectives: list[float], itl: list[float]) -> tuple[float, float, float]:
    """ITL = H + C(k) + S / k with measured C, by least squares on relative error; returns (H, S, max error)."""
    target = [y - c for y, c in zip(itl, collectives)]
    # Errors are relative to the measured ITL.
    rows = [[1.0 / y, 1.0 / (k * y)] for k, y in zip(tp, itl)]
    b = [t / y for t, y in zip(target, itl)]
    s11 = sum(r[0] ** 2 for r in rows)
    s12 = sum(r[0] * r[1] for r in rows)
    s22 = sum(r[1] ** 2 for r in rows)
    t1 = sum(r[0] * v for r, v in zip(rows, b))
    t2 = sum(r[1] * v for r, v in zip(rows, b))
    det = s11 * s22 - s12 * s12
    h, s = (t1 * s22 - t2 * s12) / det, (s11 * t2 - s12 * t1) / det
    return h, s, max(abs((h + c + s / k) / y - 1) for k, c, y in zip(tp, collectives, itl))


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(v for v in values if not math.isnan(v))
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def q1_verdict(tp: list[int], floor: list[float], itl: list[float], boot: list[list[float]]) -> dict:
    """Q1 for one run (or the mean of runs): fits, the declared verdict, and its bootstrap interval."""
    out = {}
    if len(tp) >= 3:
        f, err_p = fit_proportional(floor, itl)
        a, f2, err_f = fit_fixed(floor, itl)
        draws = [fit_fixed(floor, sample)[0] for sample in boot]
        lo, hi = (percentile(draws, 0.025), percentile(draws, 0.975)) if draws else (math.nan, math.nan)
        if err_p <= FIT_TOLERANCE:
            verdict = "constant fraction"
        elif err_f <= FIT_TOLERANCE and a > 0 and lo > 0:
            verdict = "fixed per-step cost"
        else:
            verdict = "neither"
        out.update(proportional_f=f, proportional_max_rel_err=err_p, fixed_a_ms=a, fixed_a_ci95_lo=lo,
                   fixed_a_ci95_hi=hi, fixed_f=f2, fixed_max_rel_err=err_f, fixed_share_at_max_tp=a / itl[-1],
                   verdict=verdict)
    elif len(tp) == 2:
        r0, r1 = itl[0] - floor[0], itl[1] - floor[1]
        midpoint = (1 + tp[0] / tp[1]) / 2  # a constant fraction gives kmin/kmax, a fixed cost gives 1
        draws = [(s[1] - floor[1]) / (s[0] - floor[0]) if s[0] != floor[0] else math.nan for s in boot]
        lo, hi = (percentile(draws, 0.025), percentile(draws, 0.975)) if draws else (math.nan, math.nan)
        verdict = ("closer to fixed" if lo > midpoint else
                   "closer to constant fraction" if hi < midpoint else "undetermined")
        out.update(residual_ratio=r1 / r0 if r0 else math.nan, residual_ratio_ci95_lo=lo,
                   residual_ratio_ci95_hi=hi, midpoint=midpoint, verdict=verdict)
    return out


# --------------------------------------------------------------------------- analysis


def collect(plan: dict, runs: list[dict]) -> dict:
    """Per configuration: per-run trial lists and engine details."""
    by_config = defaultdict(lambda: {"runs": {}, "engines": {}})
    for run in runs:
        engines = {(e.get("tp"), e.get("arm")): e for e in run["manifest"].get("engines", [])}
        for config in plan["configs"]:
            if config["device"] != run["manifest"]["device_key"] or config["workload"] != run["manifest"]["workload"]:
                continue
            trials = good_trials(run, config)
            entry = by_config[config["id"]]
            entry["engines"][run["name"]] = engines.get((config["tp"], config["arm"]), {})
            if len(trials) >= MIN_GOOD_TRIALS:
                entry["runs"][run["name"]] = trials
    return by_config


def summarize_config(trials_by_run: dict) -> dict:
    means = {name: _mean(t["step_ms"] for t in trials) for name, trials in trials_by_run.items()}
    if not means:
        return {}
    cis = [protocol.mean_ci95([t["step_ms"] for t in trials])[1] for trials in trials_by_run.values()]
    values = list(means.values())
    every = [t for trials in trials_by_run.values() for t in trials]
    return {
        "itl_ms": statistics.fmean(values),
        "itl_ms_by_run": "|".join(f"{v:.4f}" for v in values),
        "itl_ci95_ms_max": max((c for c in cis if not math.isnan(c)), default=math.nan),
        "run_spread": (max(values) - min(values)) / statistics.fmean(values) if len(values) > 1 else math.nan,
        "step_j": statistics.fmean(_mean(t["step_j"] for t in trials) for trials in trials_by_run.values()),
        "power_w_per_gpu": _mean(t["power_w_per_gpu"] for t in every),
        "idle_w_per_gpu": _mean(t["idle_w_per_gpu"] for t in every),
        "request_itl_ms": _mean(t["request_itl_ms"] for t in every),
        "slowed_trials": sum(t["slowed"] for t in every), "good_trials": len(every),
    }


def _resample_mean(trials: list[dict], rng: random.Random) -> float:
    return statistics.fmean(trials[rng.randrange(len(trials))]["step_ms"] for _ in trials)


def _profile_steps(engine: dict, batch: int) -> dict | None:
    """Per-step kernel time by category (33-token minus 1-token trace, over 32 steps) on every rank."""
    entry = (engine.get("profile") or {}).get(str(batch))
    if not entry or any("ranks" not in entry.get(t, {}) for t in entry):
        return None
    tokens = sorted(int(t) for t in entry)
    if len(tokens) != 2:
        return None
    short, long = entry[str(tokens[0])], entry[str(tokens[1])]
    steps = tokens[1] - tokens[0]
    ranks = []
    for a, b in zip(sorted(short["ranks"], key=lambda r: not r.get("driver")),
                    sorted(long["ranks"], key=lambda r: not r.get("driver"))):
        per = {c: (b["kernel_us_total"][c] - a["kernel_us_total"][c]) / steps for c in a["kernel_us_total"]}
        ranks.append({"driver": b.get("driver"), "per_step_us": per, "graph": b.get("median_us"),
                      "graph_steps": b.get("graph_steps_with_kernels"), "graph_launches": b.get("graph_launches")})
    if not ranks:
        return None
    return {"wall_step_ms": (long["seconds"] - short["seconds"]) / steps * 1000.0, "ranks": ranks}


def analyze(root: Path) -> tuple[dict[str, str], str]:
    plan_path = root / "plan.json"
    plan = json.loads(plan_path.read_text())
    plan_sha = protocol.sha256_file(plan_path)
    predictions = {r["id"]: r for r in csv.DictReader(io.StringIO((root / "predictions.csv").read_text()))}
    rule = json.loads((root / "predictions.provenance.json").read_text())["proportional_rule"]
    runs, excluded = load_runs(root, plan, plan_sha)
    data = collect(plan, runs)
    configs = {c["id"]: c for c in plan["configs"]}
    report = [f"runs used: {len(runs)}; excluded: {len(excluded)}"]
    report += [f"  excluded {name}: {'; '.join(p[:3])}" for name, p in excluded]
    primary = plan.get("primary_cell", {})

    # Measured HBM read bandwidth of each board, by UUID, from each run's board check.
    board_bw = {}
    for run in runs:
        for gpu in (run["manifest"].get("boards", {}).get("read_bandwidth", {}) or {}).get("gpus", []):
            board_bw[(run["name"], gpu["uuid"])] = gpu["read_gb_per_s"]

    def measured_floor(run_name: str, cid: str) -> float | None:
        engine = data[cid]["engines"].get(run_name) or {}
        rates = [board_bw.get((run_name, u)) for u in engine.get("gpu_uuids", [])]
        if not rates or any(r is None for r in rates):
            return None
        pred = predictions[cid]
        return float(pred["p0_floor_ms"]) * float(pred["memory_bandwidth_gbs"]) / statistics.fmean(rates)

    # ---- summary.csv (Q3 and the per-configuration energy estimates)
    summary_rows, measured = [], {}
    for cid, config in configs.items():
        pred = predictions[cid]
        entry = data.get(cid, {"runs": {}, "engines": {}})
        stats = summarize_config(entry["runs"])
        statuses = {name: e.get("custom_allreduce") for name, e in entry["engines"].items()}
        row = {k: config[k] for k in ("id", "device", "workload", "tp", "arm", "batch")}
        row["runs_used"] = len(entry["runs"])
        row["custom_allreduce"] = "|".join(str(statuses[n]) for n in sorted(statuses))
        row.update(stats)
        for key in ("p0_floor_ms", "p0_adjusted_ms", "p1_serving_ms", "p2_composed_ms"):
            row[key] = float(pred[key])
        if stats:
            measured[cid] = stats
            k, batch, tdp = config["tp"], config["batch"], float(pred["tdp_w"])
            itl = stats["itl_ms"]
            floors = [measured_floor(name, cid) for name in entry["runs"]]
            row["p0_measured_bw_ms"] = _mean(floors)
            row["energy_j_per_token"] = stats["step_j"] / batch
            for key in ("p0_floor_ms", "p0_adjusted_ms", "p1_serving_ms", "p2_composed_ms"):
                row["measured_over_" + key.split("_")[0] + ("_adjusted" if "adjusted" in key else "")] = (
                    itl / float(pred[key]))
            u = max(0.0, min(float(pred["work_ms_per_device"]) / itl, 1.0))
            measured_j = row["energy_j_per_token"]
            row["rated_measured_time_over_measured"] = tdp * k * itl / 1000.0 / batch / measured_j
            row["proportional_measured_time_over_measured"] = (
                tdp * (rule["idle_fraction"] + rule["dynamic_fraction"] * u) * k * itl / 1000.0 / batch / measured_j)
            row["rated_p2_over_measured"] = float(pred["rated_p2_j_per_token"]) / measured_j
            row["proportional_p2_over_measured"] = float(pred["proportional_p2_j_per_token"]) / measured_j
            row["power_over_tdp"] = stats["power_w_per_gpu"] / tdp
            row["idle_over_tdp"] = stats["idle_w_per_gpu"] / tdp
        summary_rows.append(row)
    summary_by_id = {r["id"]: r for r in summary_rows}

    # ---- collectives (needed by Q1's descriptive fit and Q2)
    coll = {}
    bus = []
    transports = defaultdict(set)
    for run in runs:
        m = run["manifest"]
        for tp, entry in m.get("collectives", {}).items():
            for line in entry.get("nccl_transport", []):
                if "not available" in line:  # A100: "NVLS multicast support is not available"
                    continue
                for word in ("P2P/IPC", "P2P/CUMEM", "P2P/direct", "NVLS", "SHM", "NET"):
                    if word in line:
                        transports[(m["device_key"], int(tp))].add(word)
            for variant, body in entry.get("variants", {}).items():
                ranks = body.get("ranks")
                if not ranks:
                    continue
                for r in ranks:
                    if "bus_bandwidth" in r:
                        bus.append((m["device_key"], int(tp), run["name"], r["rank"], r["bus_bandwidth"]["bus_gb_per_s"]))
                for i, msg in enumerate(ranks[0]["messages"]):
                    key = (m["device_key"], m["workload"], int(tp), msg["batch"], variant)
                    item = coll.setdefault(key, {"graph": [], "eager": [], "gather": [], "custom": set(),
                                                 "bytes": msg["bytes"]})
                    item["graph"].append(max(r["messages"][i]["graph_us_per_op"] for r in ranks))
                    for name, field in (("eager", "torch_nccl_eager_us_per_op"), ("gather", "torch_nccl_gather_us_per_op")):
                        values = [r["messages"][i].get(field) for r in ranks]
                        if all(v is not None for v in values):
                            item[name].append(max(values))
                    item["custom"].add(bool(msg.get("custom_kernel_used")))

    def per_op(device, workload, tp, batch, custom: bool) -> float | None:
        item = coll.get((device, workload, tp, batch, "custom" if custom else "pynccl"))
        return statistics.fmean(item["graph"]) if item and item["graph"] else None

    def gather_us(device, workload, tp, batch) -> float | None:
        item = coll.get((device, workload, tp, batch, "custom"))
        return statistics.fmean(item["gather"]) if item and item["gather"] else None

    def collectives_ms(config: dict, custom: bool) -> float | None:
        """(2L + 1) graph-captured AllReduces plus one logits gather per step, from the benchmark."""
        if config["tp"] == 1:
            return 0.0
        t = per_op(config["device"], config["workload"], config["tp"], config["batch"], custom)
        g = gather_us(config["device"], config["workload"], config["tp"], config["batch"])
        if t is None or g is None:
            return None
        return ((2 * int(predictions[config["id"]]["layers"]) + 1) * t + g) / 1000.0

    coll_rows = []
    for (device, workload, tp, batch, variant), v in sorted(coll.items()):
        pred = predictions.get(configs_id(device, workload, tp, batch))
        row = {"device": device, "workload": workload, "tp": tp, "batch": batch, "bytes": v["bytes"],
               "variant": variant, "custom_kernel_used": "|".join(sorted(map(str, v["custom"]))),
               "graph_us_per_op": statistics.fmean(v["graph"]),
               "graph_us_per_op_by_run": "|".join(f"{x:.3f}" for x in v["graph"]),
               "torch_nccl_eager_us_per_op": _mean(v["eager"]), "gather_us_per_op": _mean(v["gather"]),
               "ring_predicted_us": float(pred["allreduce_us"]) if pred else None,
               "nccl_transports": "|".join(sorted(transports.get((device, tp), set())))}
        if pred:
            row["measured_over_ring"] = row["graph_us_per_op"] / float(pred["allreduce_us"])
        coll_rows.append(row)
    for device, tp, run_name, rank, gbs in sorted(bus):
        coll_rows.append({"device": device, "tp": tp, "variant": "bus_bandwidth_256MiB", "run": run_name,
                          "rank": rank, "bus_gb_per_s": gbs})

    # ---- tp_scaling.csv (Q1)
    rng = random.Random(plan["seed"])
    groups = defaultdict(list)
    for cid, config in configs.items():
        if config["arm"] == "default" and cid in measured:
            groups[(config["device"], config["workload"], config["batch"])].append(config)
    scaling_rows = []
    for (device, workload, batch), members in sorted(groups.items()):
        members.sort(key=lambda c: c["tp"])
        parallel = [c for c in members if c["tp"] > 1]
        is_primary = (device, workload, batch) == (primary.get("device"), primary.get("workload"), primary.get("batch"))
        tps = [c["tp"] for c in parallel]
        base = {"device": device, "workload": workload, "batch": batch, "primary": is_primary,
                "tp": "|".join(map(str, tps))}
        run_names = sorted(set.intersection(*(set(data[c["id"]]["runs"]) for c in parallel))) if parallel else []
        for floor_name in ("p0_floor_ms", "p0_adjusted_ms", "p0_measured_bw"):
            row = {**base, "floor": floor_name}
            per_run = []
            for name in run_names:
                trials = [data[c["id"]]["runs"][name] for c in parallel]
                itl = [_mean(t["step_ms"] for t in ts) for ts in trials]
                if floor_name == "p0_measured_bw":
                    floor = [measured_floor(name, c["id"]) for c in parallel]
                    if any(f is None for f in floor):
                        continue
                else:
                    floor = [float(predictions[c["id"]][floor_name]) for c in parallel]
                boot = [[_resample_mean(ts, rng) for ts in trials] for _ in range(BOOTSTRAP)]
                result = q1_verdict(tps, floor, itl, boot)
                if result:
                    per_run.append((name, itl, floor, result))
            if not per_run:
                continue
            verdicts = {r[3]["verdict"] for r in per_run}
            row["verdict"] = verdicts.pop() if len(verdicts) == 1 else "undetermined"
            row["runs"] = len(per_run)
            row["verdict_by_run"] = "|".join(r[3]["verdict"] for r in per_run)
            itl_mean = [statistics.fmean(r[1][i] for r in per_run) for i in range(len(tps))]
            floor_mean = [statistics.fmean(r[2][i] for r in per_run) for i in range(len(tps))]
            row["itl_ms"] = "|".join(f"{v:.4f}" for v in itl_mean)
            row["floor_ms"] = "|".join(f"{v:.4f}" for v in floor_mean)
            row["residual_ms"] = "|".join(f"{y - p:.4f}" for y, p in zip(itl_mean, floor_mean))
            for key in ("fixed_a_ms", "fixed_f", "fixed_share_at_max_tp", "proportional_max_rel_err",
                        "fixed_max_rel_err", "residual_ratio", "fixed_a_ci95_lo", "fixed_a_ci95_hi",
                        "residual_ratio_ci95_lo", "residual_ratio_ci95_hi"):
                values = [r[3][key] for r in per_run if key in r[3]]
                if values:
                    row[key + "_by_run"] = "|".join(f"{v:.6g}" for v in values)
            row.update({f"mean_of_runs_{k}": v for k, v in q1_verdict(tps, floor_mean, itl_mean, []).items()
                        if not k.endswith(("ci95_lo", "ci95_hi"))})
            scaling_rows.append(row)
        # Descriptive: ITL = H + C(k) + S/k over every degree, with C from the benchmark.
        coll_ms = [collectives_ms(c, _engine_custom(data, c["id"])) for c in members]
        if all(v is not None for v in coll_ms) and len(members) >= 3:
            itl_all = [measured[c["id"]]["itl_ms"] for c in members]
            h, s, err = fit_mechanistic([c["tp"] for c in members], coll_ms, itl_all)
            scaling_rows.append({**base, "tp": "|".join(str(c["tp"]) for c in members), "floor": "mechanistic_fit",
                                 "itl_ms": "|".join(f"{v:.4f}" for v in itl_all),
                                 "collectives_ms": "|".join(f"{v:.4f}" for v in coll_ms),
                                 "fit_h_ms": h, "fit_s_ms": s, "fit_max_rel_err": err})

    # ---- profile.csv
    profile_rows, profile_index = [], {}
    for cid, config in configs.items():
        if config["arm"] not in plan["profile"]["arms"] or config["batch"] not in plan["profile"]["batches"]:
            continue
        for name, engine in data.get(cid, {"engines": {}})["engines"].items():
            steps = _profile_steps(engine or {}, config["batch"])
            if steps is None:
                continue
            driver = next((r for r in steps["ranks"] if r["driver"]), steps["ranks"][0])
            row = {"id": cid, "device": config["device"], "workload": config["workload"], "tp": config["tp"],
                   "arm": config["arm"], "batch": config["batch"], "run": name, "ranks": len(steps["ranks"]),
                   "profiled_step_ms": steps["wall_step_ms"]}
            if cid in measured:
                row["profiled_over_timed"] = steps["wall_step_ms"] / measured[cid]["itl_ms"]
            for c, v in driver["per_step_us"].items():
                row[f"{c}_us_per_step"] = v
            kernels = sum(driver["per_step_us"].values())
            row["kernel_us_per_step"] = kernels
            row["not_in_kernels_us_per_step"] = steps["wall_step_ms"] * 1000.0 - kernels
            coll_values = [r["per_step_us"].get("collective", 0.0) for r in steps["ranks"]]
            row["collective_us_min_rank"], row["collective_us_max_rank"] = min(coll_values), max(coll_values)
            graph = driver.get("graph") or {}
            row["graph_steps"] = driver.get("graph_steps")
            for key in ("span", "idle_in_graph", "gap", "gap_idle", "graph_gemm", "graph_attention",
                        "graph_collective", "graph_other", "between_collective", "between_gemm", "between_other"):
                if key in graph:
                    row[f"graph_median_{key}_us"] = graph[key]
            if graph.get("graph_gemm"):
                row["gemm_achieved_gb_per_s"] = (float(predictions[cid]["layer_weight_bytes_per_device"])
                                                 / (graph["graph_gemm"] * 1e-6) / 1e9)
            profile_rows.append(row)
            profile_index.setdefault(cid, []).append(row)

    # ---- overhead.csv (Q2 and Q6)
    def q6_columns(device, workload, batch, c: dict, itl: float, custom: bool) -> dict:
        nccl = configs.get(c["id"].replace("-default-", "-nccl-"))
        if not (nccl and nccl["id"] in measured):
            return {}
        delta = measured[nccl["id"]]["itl_ms"] - itl
        out = {"nccl_itl_ms": measured[nccl["id"]]["itl_ms"], "nccl_minus_default_ms": delta}
        t_nccl = per_op(device, workload, c["tp"], batch, False)
        t_custom = per_op(device, workload, c["tp"], batch, True)
        if t_nccl is not None and t_custom is not None and custom:
            predicted = (2 * int(predictions[c["id"]]["layers"]) + 1) * (t_nccl - t_custom) / 1000.0
            out.update(nccl_predicted_delta_ms=predicted,
                       nccl_measured_over_predicted=delta / predicted if predicted else math.nan)
        return out

    over_rows = []
    for (device, workload, batch), members in sorted(groups.items()):
        members.sort(key=lambda c: c["tp"])
        k0 = members[0]
        itl0 = measured[k0["id"]]["itl_ms"]
        prof0 = profile_index.get(k0["id"], [])
        faithful0 = [p for p in prof0 if abs(p.get("profiled_over_timed", math.inf) - 1) <= PROFILE_FIDELITY]
        h0 = _mean(p["not_in_kernels_us_per_step"] / 1000.0 for p in faithful0) if faithful0 else None
        c0_trace = _mean(p["collective_us_per_step"] / 1000.0 for p in prof0) if prof0 else None
        c0_bench = collectives_ms(k0, _engine_custom(data, k0["id"]))
        # Q6 also covers the smallest degree when it has an nccl arm (70B starts at TP = 2).
        custom0 = _engine_custom(data, k0["id"])
        q6_k0 = q6_columns(device, workload, batch, k0, itl0, custom0)
        if q6_k0:
            over_rows.append({"device": device, "workload": workload, "batch": batch, "k0": k0["tp"],
                              "tp": k0["tp"], "custom_allreduce": custom0, "itl_ms": itl0, **q6_k0})
        for c in members[1:]:
            itl = measured[c["id"]]["itl_ms"]
            custom = _engine_custom(data, c["id"])
            scale = k0["tp"] / c["tp"]
            x = itl - itl0 * scale
            row = {"device": device, "workload": workload, "batch": batch, "k0": k0["tp"], "tp": c["tp"],
                   "custom_allreduce": custom, "itl_ms": itl, "ideal_from_k0_ms": itl0 * scale, "tp_overhead_ms": x}
            if h0 is not None:
                xh = itl - (h0 + (itl0 - h0) * scale)
                row.update(host_time_k0_ms=h0, tp_overhead_host_fixed_ms=xh)
            prof = profile_index.get(c["id"], [])
            if prof and c0_trace is not None:
                ct = _mean(p["collective_us_per_step"] / 1000.0 for p in prof) - c0_trace * scale
                row["collectives_trace_ms"] = ct
                row["collectives_trace_over_overhead"] = ct / x if x else math.nan
                if "tp_overhead_host_fixed_ms" in row and row["tp_overhead_host_fixed_ms"]:
                    row["collectives_trace_over_overhead_host_fixed"] = ct / row["tp_overhead_host_fixed_ms"]
            cb = collectives_ms(c, custom)
            if cb is not None and c0_bench is not None:
                row["collectives_bench_ms"] = cb - c0_bench * scale
                row["collectives_bench_over_overhead"] = row["collectives_bench_ms"] / x if x else math.nan
            row.update(q6_columns(device, workload, batch, c, itl, custom))
            over_rows.append(row)

    # ---- energy_choice.csv (Q4)
    energy_rows = []
    for (device, workload, batch), members in sorted(groups.items()):
        members.sort(key=lambda c: c["tp"])
        degrees = [c["tp"] for c in members]
        meter = {c["tp"]: summary_by_id[c["id"]]["energy_j_per_token"] for c in members}
        rated = {c["tp"]: float(predictions[c["id"]]["rated_p2_j_per_token"]) for c in members}
        prop = {c["tp"]: float(predictions[c["id"]]["proportional_p2_j_per_token"]) for c in members}
        k_min = degrees[0]
        energy_rows.append({
            "device": device, "workload": workload, "batch": batch, "tp": "|".join(map(str, degrees)),
            "j_per_token": "|".join(f"{meter[k]:.5g}" for k in degrees),
            "measured_over_smallest_tp": "|".join(f"{meter[k] / meter[k_min]:.4f}" for k in degrees),
            "rated_p2_over_smallest_tp": "|".join(f"{rated[k] / rated[k_min]:.4f}" for k in degrees),
            "proportional_p2_over_smallest_tp": "|".join(f"{prop[k] / prop[k_min]:.4f}" for k in degrees),
            "meter_least_tp": min(meter, key=meter.get), "rated_p2_least_tp": min(rated, key=rated.get),
            "proportional_p2_least_tp": min(prop, key=prop.get),
            "itl_ms": "|".join(f"{measured[c['id']]['itl_ms']:.4f}" for c in members),
        })

    # ---- consistency.csv
    cons_rows = []
    earlier = root.resolve().parent / "gpu-energy-workloads" / "summary.csv"
    if earlier.exists():
        old = list(csv.DictReader(io.StringIO(earlier.read_text())))
        for cid, stats in measured.items():
            c = configs[cid]
            if c["tp"] != 1 or c["workload"] != "llama31_8b" or c["arm"] != "default":
                continue
            match = [r for r in old if r["device"] == c["device"] and r["phase"] == "decode"
                     and r["workload"].endswith("Llama3_8B") and r["batch"] == str(c["batch"])
                     and r["prompt_tokens"] == str(c["prompt_tokens"])]
            if match:
                then = float(match[0]["measured_s_per_unit"]) * 1000  # that summary is in seconds
                cons_rows.append({"check": "tp1_vs_gpu_energy_workloads", "id": cid, "value": stats["itl_ms"],
                                  "reference": then, "difference": stats["itl_ms"] / then - 1})
    else:
        report.append(f"TP = 1 check against the earlier test skipped: no {earlier}")
    for cid, stats in measured.items():
        if not math.isnan(stats["run_spread"]) and stats["run_spread"] > RUN_SPREAD_FLAG:
            cons_rows.append({"check": "run_spread_over_5pct", "id": cid, "difference": stats["run_spread"]})
        if stats["request_itl_ms"]:
            cons_rows.append({"check": "request_metric_itl", "id": cid, "value": stats["itl_ms"],
                              "reference": stats["request_itl_ms"],
                              "difference": stats["itl_ms"] / stats["request_itl_ms"] - 1})
    slowed = sum(s["slowed_trials"] for s in measured.values())
    total = sum(s["good_trials"] for s in measured.values())
    cons_rows.append({"check": "trials_with_slowdown_reason", "id": "all", "value": slowed, "reference": total,
                      "difference": slowed / total if total else math.nan})
    for run in runs:
        m = run["manifest"]
        cpu = m.get("cpu_benchmark", {})
        cons_rows.append({"check": "cpu_benchmark_seconds", "id": run["name"], "value": cpu.get("seconds"),
                          "reference": cpu.get("cpu_model")})
        for gpu, idle in zip(m.get("gpus", []), m.get("boards", {}).get("idle_w", [])):
            rate = board_bw.get((run["name"], gpu["uuid"]))
            cons_rows.append({"check": "board", "id": f"{run['name']}/{gpu['uuid']}", "value": rate,
                              "reference": idle, "difference": gpu.get("enforced_power_limit_mw")})

    outputs = {
        "summary.csv": _csv(summary_rows), "tp_scaling.csv": _csv(scaling_rows), "overhead.csv": _csv(over_rows),
        "collectives.csv": _csv(coll_rows), "energy_choice.csv": _csv(energy_rows),
        "profile.csv": _csv(profile_rows), "consistency.csv": _csv(cons_rows),
    }
    missing = [cid for cid in configs if cid not in measured]
    report.append(f"configurations measured: {len(measured)} of {len(configs)}")
    if missing:
        report.append("not measured: " + ", ".join(missing))
    return outputs, "\n".join(report)


def configs_id(device: str, workload: str, tp: int, batch: int, arm: str = "default") -> str:
    return f"{device.lower()}-{workload.replace('_', '-')}-tp{tp}-{arm}-b{batch}"


def _engine_custom(data: dict, cid: str) -> bool:
    statuses = {e.get("custom_allreduce") for e in data[cid]["engines"].values() if e}
    return statuses == {True}


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.6g}"
    return str(value)


def _csv(rows: list[dict]) -> str:
    columns = []
    for row in rows:
        columns += [k for k in row if k not in columns]
    out = io.StringIO()
    writer = csv.DictWriter(out, columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _fmt(row.get(k)) for k in columns})
    return out.getvalue()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    missing = [p.parent.name for p in sorted((args.data / "runs").glob("*/manifest.json"))
               if not (p.parent / "trials.jsonl").exists()]
    if missing:  # a checkout without the raw data would replace every result with an empty table
        print(f"{len(missing)} runs have no trials.jsonl ({missing[0]}, ...). It is part of the raw data, which is "
              "not in this repository. Nothing was written.", file=sys.stderr)
        return 1
    outputs, report = analyze(args.data)
    print(report)
    stale = []
    for name, text in outputs.items():
        target = args.data / name
        if args.check:
            if not target.exists() or target.read_text() != text:
                stale.append(name)
        else:
            target.write_text(text)
    if stale:
        print("stale: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
