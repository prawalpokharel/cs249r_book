#!/usr/bin/env python3
"""Part C's analysis: measured bandwidth, efficiency, knees, labels and held-out errors.

Usage: python3 analyze_c.py PREDICTIONS_DIR OUT_DIR [RUNS_DIR]

PREDICTIONS_DIR is predict_c.py's frozen output. The analysis recomputes those
predictions and refuses to go on if any differs. RUNS_DIR defaults to runs/ and
only sessions whose launch.json says "counted" are read. Pilot runs live in
pilot-runs/ and are never read.

Aggregation (PLAN-C.md): the median time of a point in each pass, then the median
over passes for each instance, then the median over instances, with the min and
max over instances. per_instance.csv lists every instance's value. Every table has
an "all" row and a "clean" row. Clean leaves out pass values whose timed loop ran
during a thermal or hardware slowdown, and values with no readable telemetry.
BabelStream values are its fastest iteration.

Fit set: bandwidth (sustained = read rate at the plan's size) and square GEMMs
(efficiency = mean of the median rates at the plan's eta sizes over the registry
rate). Held out: model-shaped GEMMs and attention. C1 predicts the held-out points
from the fit set alone.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import grid  # noqa: E402
import launchlib  # noqa: E402
import predict_c  # noqa: E402
from suite.timing import decode_floats  # noqa: E402

HELD_OUT_KINDS = ("gemm", "attention_prefill", "attention_decode")
VARIANTS = ("all", "clean")


# ----------------------------------------------------------------------------- loading
def flag_mask(plan: dict) -> int:
    mask = 0
    for bit in plan["telemetry"]["flag_reasons"].values():
        mask |= int(bit)
    return mask


def telemetry_rows(result: dict) -> list[dict]:
    tel = result.get("telemetry") or {}
    columns = tel.get("columns") or {}
    if not columns or not tel.get("rows"):
        return []
    decoded = {name: decode_floats(blob) for name, blob in columns.items()}
    t0 = tel.get("t0", 0.0)
    out = []
    for i in range(tel["rows"]):
        row = {name: values[i] for name, values in decoded.items()}
        row["t"] = t0 + row["t"]
        out.append(row)
    return out


def point_telemetry(samples: list[dict], t_start_ns: int, t_end_ns: int, mask: int) -> dict:
    """Telemetry over one point's timed loop. flagged is True, False, or None when unknown.

    Unknown means no sample fell in the window or a sample's reasons could not be read.
    The clean variant keeps only points with flagged False.
    """
    lo, hi = t_start_ns / 1e9, t_end_ns / 1e9
    window = [s for s in samples if lo <= s["t"] <= hi]
    if not window:
        return {"samples": 0, "flagged": None, "power_cap_share": math.nan, "sm_mhz_mean": math.nan,
                "temp_c_max": math.nan}
    known = [int(s["reasons"]) for s in window if math.isfinite(s["reasons"])]
    if any(r & mask for r in known):
        flagged = True
    elif len(known) < len(window):
        flagged = None
    else:
        flagged = False
    finite = [s for s in window if math.isfinite(s["sm_mhz"])]
    temps = [s["temp_c"] for s in window if math.isfinite(s["temp_c"])]
    return {"samples": len(window), "flagged": flagged,
            "power_cap_share": sum(1 for r in known if r & 4) / len(known) if known else math.nan,
            "sm_mhz_mean": statistics.fmean(s["sm_mhz"] for s in finite) if finite else math.nan,
            "temp_c_max": max(temps) if temps else math.nan}


def telemetry_window(rec: dict) -> tuple[int, int] | None:
    """The timed loop when the suite recorded it, else the whole point."""
    if "timed_start_ns" in rec and "timed_end_ns" in rec:
        return rec["timed_start_ns"], rec["timed_end_ns"]
    if "t_start" in rec and "t_end" in rec:
        return rec["t_start"], rec["t_end"]
    return None


def load_observations(plan: dict, runs_dir: Path) -> tuple[list[dict], list[dict]]:
    """(observations, instances). One observation per (instance, pass, point)."""
    mask = flag_mask(plan)
    observations, instances = [], []
    for run_dir, record in launchlib.records(runs_dir):
        if record.get("status") != "counted":
            continue
        device = record["device"]
        instance = run_dir.name
        info = {"instance": instance, "device": device, "provider": record.get("provider"),
                "cloud": record.get("cloud"), "gpu_hash": record.get("gpu_hash"), "env": {}}
        for path in launchlib.result_files(run_dir):
            result = json.loads(path.read_text())
            if result.get("unit") == "env":
                if result.get("pass") == 1:
                    info["env"] = {"torch": result.get("torch", {}).get("version"),
                                   "cuda": result.get("torch", {}).get("cuda"),
                                   "driver": result.get("nvml", {}).get("driver"),
                                   "name": result.get("gpu", {}).get("name"),
                                   "power_limit_mw": result.get("nvml", {}).get("power_limit_mw"),
                                   "cublas": result.get("packages", {}).get("nvidia-cublas-cu12")}
                continue
            samples = telemetry_rows(result)
            for rec in result.get("points", []):
                obs = {"device": device, "instance": instance, "pass": result["pass"], "point_id": rec["id"],
                       "error": rec.get("error"), "skipped": rec.get("skipped")}
                timed = False
                if rec.get("mode") == "babelstream" and "min_runtime" in rec:
                    # PLAN-C.md: BabelStream rates come from its fastest iteration
                    obs.update(median_s=rec["min_runtime"], min_s=rec["min_runtime"],
                               avg_s=rec.get("avg_runtime", math.nan), mode="babelstream")
                    timed = True
                elif "median_s" in rec:
                    obs.update(median_s=rec["median_s"], min_s=rec.get("min_s", math.nan), mode=rec.get("mode"),
                               copies=rec.get("copies"), kernels=rec.get("kernels"),
                               kernel_s=rec.get("kernel_s", math.nan), probe_s=rec.get("probe_s", math.nan),
                               alt=rec.get("alt"))
                    timed = True
                if timed:
                    window = telemetry_window(rec)
                    obs.update(point_telemetry(samples, *window, mask) if window else
                               {"samples": 0, "flagged": None, "power_cap_share": math.nan})
                observations.append(obs)
        instances.append(info)
    return observations, instances


# ----------------------------------------------------------------------------- aggregation
def instance_values(observations: list[dict], variant: str) -> dict:
    """{(device, instance, point_id): median over passes} for one variant."""
    by = {}
    for o in observations:
        if o.get("error") or o.get("skipped") or not math.isfinite(o.get("median_s", math.nan)):
            continue
        if variant == "clean" and o.get("flagged") is not False:
            continue
        by.setdefault((o["device"], o["instance"], o["point_id"]), []).append(o["median_s"])
    return {key: statistics.median(values) for key, values in by.items()}


def across(values: list[float]) -> dict:
    """Median, min and max over instances."""
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return {"median": math.nan, "min": math.nan, "max": math.nan, "n": 0}
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "n": len(values)}


def per_device(inst: dict) -> dict:
    """{(device, point_id): {instance: value}}"""
    out = {}
    for (device, instance, pid), value in inst.items():
        out.setdefault((device, pid), {})[instance] = value
    return out


# ----------------------------------------------------------------------------- fits
def fit_knee(ms: list[float], ts: list[float]) -> dict:
    """Least-squares fit of log t = log max(a, b M), knee at a/b.

    The optimum either lies inside one interval between grid values (then the free
    fit of that split is consistent) or sits on a grid value. Both kinds of
    candidate are scored and the lowest residual wins.
    """
    pts = sorted((math.log(m), math.log(t)) for m, t in zip(ms, ts, strict=True) if m > 0 and t > 0)
    if len(pts) < 4:
        return {"knee_m": math.nan, "kind": "too few points", "rmse": math.nan, "n": len(pts)}
    x = [p[0] for p in pts]
    y = [p[1] for p in pts]

    def sse(la, lk):
        return sum((yi - max(la, la + xi - lk)) ** 2 for xi, yi in zip(x, y, strict=True))

    candidates = []
    la = statistics.fmean(y)
    candidates.append((sse(la, math.inf), math.inf, "flat"))
    lb = statistics.fmean(yi - xi for xi, yi in zip(x, y, strict=True))
    candidates.append((sum((yi - lb - xi) ** 2 for xi, yi in zip(x, y, strict=True)), -math.inf, "linear"))
    for j in range(1, len(x)):
        la = statistics.fmean(y[:j])
        lb = statistics.fmean(yi - xi for xi, yi in zip(x[j:], y[j:], strict=True))
        lk = la - lb
        if x[j - 1] <= lk <= x[j]:
            candidates.append((sse(la, lk), lk, "interior"))
    for lk in x:
        la = statistics.fmean(yi - max(0.0, xi - lk) for xi, yi in zip(x, y, strict=True))
        candidates.append((sse(la, lk), lk, "grid"))
    best = min(candidates, key=lambda c: c[0])
    knee = math.exp(best[1]) if math.isfinite(best[1]) else best[1]
    return {"knee_m": knee, "kind": best[2], "rmse": math.sqrt(best[0] / len(x)), "n": len(x)}


def ratio_stats(ratios: list[float], within: list[float]) -> dict:
    ratios = [r for r in ratios if r > 0 and math.isfinite(r)]
    if not ratios:
        return {"n": 0}
    errors = [abs(r - 1) for r in ratios]
    out = {"n": len(ratios), "gmean_ratio": math.exp(statistics.fmean(math.log(r) for r in ratios)),
           "median_abs_error": statistics.median(errors)}
    for w in within:
        out[f"share_within_{round(w * 100)}pct"] = sum(e <= w for e in errors) / len(errors)
    return out


# ----------------------------------------------------------------------------- analysis
class Analysis:
    def __init__(self, plan: dict, registry, observations: list[dict], instances: list[dict]):
        self.plan = plan
        self.registry = registry
        self.obs = observations
        self.instances = instances
        self.points = {d: {p["id"]: p for p in grid.all_points(plan, d)} for d in plan["devices"]}
        self.inst = {v: instance_values(observations, v) for v in VARIANTS}
        self.dev = {v: per_device(self.inst[v]) for v in VARIANTS}

    def devices(self) -> list[str]:
        return [d for d in self.plan["devices"] if any(i["device"] == d for i in self.instances)]

    # -- question 1
    def bandwidth(self) -> list[dict]:
        rows = []
        for variant in VARIANTS:
            for device in self.devices():
                reg = self.registry.bandwidth(device)
                for pid, point in self.points[device].items():
                    if point["kind"] not in ("bandwidth", "babelstream"):
                        continue
                    values = self.dev[variant].get((device, pid), {})
                    rates = [point["bytes"] / t for t in values.values()]
                    agg = across(rates)
                    rows.append({"variant": variant, "device": device, "point_id": pid, "kind": point["kind"],
                                 "kernel": point["kernel"], "bytes": point["bytes"],
                                 "rate_gbs_median": agg["median"] / 1e9, "rate_gbs_min": agg["min"] / 1e9,
                                 "rate_gbs_max": agg["max"] / 1e9, "instances": agg["n"],
                                 "over_registry": agg["median"] / reg})
        return rows

    def sustained(self, device: str, variant: str = "all") -> dict:
        spec = self.plan["bandwidth"]["sustained"]
        pid = f"bw/{spec['kernel']}/2^{spec['touched_bytes_log2']}"
        point = self.points[device][pid]
        values = self.dev[variant].get((device, pid), {})
        return {"point_id": pid, **across([point["bytes"] / t for t in values.values()])}

    def sustained_table(self) -> list[dict]:
        """Sustained bandwidth per device, with copy and triad at the same size and uBenchX beside it."""
        spec = self.plan["bandwidth"]
        size = spec["sustained"]["touched_bytes_log2"]
        ubench = spec.get("ubenchx_gbs", {})
        rows = []
        for variant in VARIANTS:
            for device in self.devices():
                reg = self.registry.bandwidth(device)
                row = {"variant": variant, "device": device, "registry_gbs": reg / 1e9}
                for kernel in spec["kernels"]:
                    pid = f"bw/{kernel}/2^{size}"
                    point = self.points[device][pid]
                    agg = across([point["bytes"] / t for t in self.dev[variant].get((device, pid), {}).values()])
                    row.update({f"{kernel}_gbs_median": agg["median"] / 1e9, f"{kernel}_gbs_min": agg["min"] / 1e9,
                                f"{kernel}_gbs_max": agg["max"] / 1e9, f"{kernel}_instances": agg["n"],
                                f"{kernel}_over_registry": agg["median"] / reg})
                ub = ubench.get(device)
                row["ubenchx_gbs"] = ub if ub is not None else math.nan
                row["read_over_ubenchx"] = row["read_gbs_median"] / ub if ub else math.nan
                rows.append(row)
        return rows

    # -- question 2
    def gemm_rates(self, device: str, precision: str, variant: str = "all") -> dict:
        """{instance: mean of the median rates at the eta sizes}"""
        sizes = self.plan["gemm_square"]["eta_sizes"]
        per_size = []
        for n in sizes:
            pid = f"sq/{precision}/{n}"
            if pid not in self.points[device]:
                return {}
            values = self.dev[variant].get((device, pid), {})
            per_size.append({i: self.points[device][pid]["flops"] / t for i, t in values.items()})
        common = set.intersection(*(set(d) for d in per_size)) if per_size else set()
        return {i: statistics.fmean(d[i] for d in per_size) for i in common}

    def eta(self) -> list[dict]:
        rows = []
        datasheet = self.plan["prediction"].get("datasheet_dense_tflops", {})
        for variant in VARIANTS:
            for device in self.devices():
                for precision in grid.device_precisions(self.plan, device, self.plan["gemm_square"]["precisions"]):
                    rates = self.gemm_rates(device, precision, variant)
                    reg = self.registry.peak_flops(device, precision)
                    key, fallback = self.registry.rate_key(device, precision)
                    rate = across(list(rates.values()))
                    eta = across([r / reg for r in rates.values()])
                    sheet_key = self.plan["prediction"]["precision_map"].get(precision, precision)
                    sheet = (datasheet.get(device) or {}).get(sheet_key)
                    rows.append({"variant": variant, "device": device, "precision": precision, "rate_key": key,
                                 "fallback": fallback, "registry_tflops": reg / 1e12,
                                 "datasheet_tflops": sheet if sheet is not None else math.nan,
                                 "measured_tflops_median": rate["median"] / 1e12,
                                 "measured_tflops_min": rate["min"] / 1e12, "measured_tflops_max": rate["max"] / 1e12,
                                 "instances": rate["n"],
                                 "eta_median": math.nan if fallback else eta["median"],
                                 "eta_min": math.nan if fallback else eta["min"],
                                 "eta_max": math.nan if fallback else eta["max"],
                                 "over_datasheet": rate["median"] / (sheet * 1e12) if sheet else math.nan})
        return rows

    def c1_inputs(self, device: str, variant: str = "all") -> dict:
        """Fit-set inputs of C1: sustained bandwidth and the measured rate of each precision."""
        rates = {}
        for precision in grid.device_precisions(self.plan, device, ["fp16", "bf16", "fp8"]):
            measured = across(list(self.gemm_rates(device, precision, variant).values()))["median"]
            rates[precision] = measured
        return {"bandwidth": self.sustained(device, variant)["median"], "rates": rates}

    # -- held-out predictions
    def c1_time(self, device: str, point: dict, inputs: dict) -> dict:
        rate = inputs["rates"].get(point["precision"], math.nan)
        if not (math.isfinite(rate) and math.isfinite(inputs["bandwidth"])):
            return {"time_s": math.nan, "bound": ""}
        return self.registry.time(point["flops"], point["bytes"], rate, inputs["bandwidth"])

    def registry_time(self, device: str, point: dict) -> dict:
        eta = self.plan["prediction"]["efficiency"]
        peak = self.registry.peak_flops(device, point["precision"])
        return self.registry.time(point["flops"], point["bytes"], peak * eta, self.registry.bandwidth(device))

    def held_out(self) -> list[dict]:
        rows = []
        for variant in VARIANTS:
            for device in self.devices():
                inputs = self.c1_inputs(device, variant)
                for pid, point in self.points[device].items():
                    if point["kind"] not in HELD_OUT_KINDS or point["unit"] == "gemm_square":
                        continue
                    agg = across(list(self.dev[variant].get((device, pid), {}).values()))
                    reg = self.registry_time(device, point)
                    c1 = self.c1_time(device, point, inputs)
                    rows.append({"variant": variant, "device": device, "point_id": pid, "kind": point["kind"],
                                 "precision": point["precision"], "warm": point["warm"], "m": point.get("m"),
                                 "measured_s": agg["median"], "measured_min_s": agg["min"],
                                 "measured_max_s": agg["max"], "instances": agg["n"],
                                 "registry_s": reg["time_s"], "registry_bound": reg["bound"],
                                 "c1_s": c1["time_s"], "c1_bound": c1["bound"],
                                 "registry_ratio": reg["time_s"] / agg["median"] if agg["n"] else math.nan,
                                 "c1_ratio": c1["time_s"] / agg["median"] if agg["n"] else math.nan})
        return rows

    # -- question 3
    def knee_fits(self, variant: str, device: str, model_key: str, matrix: str, precision: str) -> dict:
        """{instance: fit} of the cold model-shaped GEMMs of one matrix."""
        fits = {}
        for inst in sorted({i["instance"] for i in self.instances if i["device"] == device}):
            ms, ts = [], []
            for m in self.plan["gemm_shapes"]["m_values"]:
                t = self.inst[variant].get((device, inst, f"mm/{model_key}/{matrix}/{precision}/M{m}/cold"))
                if t is not None:
                    ms.append(m)
                    ts.append(t)
            fits[inst] = fit_knee(ms, ts)
        return fits

    def knees(self) -> list[dict]:
        """Knee per matrix. A flat fit (knee above the grid) counts as +inf and a linear
        fit (knee below the grid) as -inf in the median. The counts of each are reported."""
        rows = []
        eta = self.plan["prediction"]["efficiency"]
        for variant in VARIANTS:
            for device in self.devices():
                inputs = self.c1_inputs(device, variant)
                for model_key, model in self.plan["models"].items():
                    for precision in grid.device_precisions(self.plan, device, ["fp16", "bf16", "fp8"]):
                        a, w, o = predict_c.gemm_byte_sizes(self.plan, precision)
                        for matrix in self.plan["gemm_shapes"]["matrices"]:
                            n, k = grid.model_matrices(model)[matrix]
                            fits = list(self.knee_fits(variant, device, model_key, matrix, precision).values())
                            knees = sorted(f["knee_m"] for f in fits if not math.isnan(f["knee_m"]))
                            median = statistics.median(knees) if knees else math.nan
                            reg_rate = self.registry.peak_flops(device, precision) * eta
                            rows.append({"variant": variant, "device": device, "model": model_key, "matrix": matrix,
                                         "precision": precision, "knee_m_median": median,
                                         "knee_m_min": knees[0] if knees else math.nan,
                                         "knee_m_max": knees[-1] if knees else math.nan, "instances": len(knees),
                                         "fits_flat": sum(f["kind"] == "flat" for f in fits),
                                         "fits_linear": sum(f["kind"] == "linear" for f in fits),
                                         "fits_too_few_points": sum(f["kind"] == "too few points" for f in fits),
                                         "fit_rmse_max": max((f["rmse"] for f in fits if math.isfinite(f["rmse"])),
                                                             default=math.nan),
                                         "registry_knee_m": predict_c.knee_m(n, k, a, w, o, reg_rate,
                                                                             self.registry.bandwidth(device)),
                                         "c1_knee_m": predict_c.knee_m(n, k, a, w, o, inputs["rates"][precision],
                                                                       inputs["bandwidth"])
                                         if math.isfinite(inputs["rates"].get(precision, math.nan)) else math.nan})
        return rows

    def labels(self, knee_rows: list[dict], held: list[dict]) -> list[dict]:
        margin = self.plan["analysis"]["label_margin_octaves"]
        knee_of = {(r["variant"], r["device"], r["model"], r["matrix"], r["precision"]): r["knee_m_median"]
                   for r in knee_rows}
        rows = []
        for h in held:
            if h["kind"] != "gemm" or h["warm"] or not h["instances"]:
                continue
            point = self.points[h["device"]][h["point_id"]]
            knee = knee_of.get((h["variant"], h["device"], point["model"], point["matrix"], point["precision"]))
            m_values = self.plan["gemm_shapes"]["m_values"]
            if knee == math.inf:  # flat over the grid: the knee is at least the largest M
                ref, only = max(m_values), "memory"
            elif knee == -math.inf:  # linear over the grid: the knee is at most the smallest M
                ref, only = min(m_values), "compute"
            elif knee is not None and math.isfinite(knee) and knee > 0:
                ref, only = knee, None
            else:
                continue
            distance = math.log2(point["m"] / ref)
            if abs(distance) <= margin:
                continue
            measured = "compute" if distance > 0 else "memory"
            if only and measured != only:
                continue
            rows.append({"variant": h["variant"], "device": h["device"], "point_id": h["point_id"],
                         "measured_knee_m": knee, "knee_is_bound": only is not None,
                         "octaves_from_knee": distance, "measured_regime": measured,
                         "registry_bound": h["registry_bound"], "c1_bound": h["c1_bound"],
                         "registry_agrees": h["registry_bound"] == measured, "c1_agrees": h["c1_bound"] == measured})
        return rows

    def label_summary(self, labels: list[dict]) -> list[dict]:
        groups = {}
        for r in labels:
            for device in (r["device"], "all"):
                groups.setdefault((r["variant"], device), []).append(r)
        return [{"variant": v, "device": d, "n": len(rows),
                 "registry_agree_share": sum(r["registry_agrees"] for r in rows) / len(rows),
                 "c1_agree_share": sum(r["c1_agrees"] for r in rows) / len(rows)}
                for (v, d), rows in sorted(groups.items())]

    # -- question 4
    def group_of(self, h: dict) -> str | None:
        """The declared Q4 group of a held-out point (plan.json analysis.q4_groups)."""
        for name, spec in self.plan["analysis"]["q4_groups"].items():
            if h["kind"] != spec["kind"]:
                continue
            if spec["kind"] != "gemm":
                return name
            if h["warm"]:
                continue
            lo, hi = spec.get("m_min"), spec.get("m_max")
            if (lo is None or h["m"] >= lo) and (hi is None or h["m"] <= hi):
                return name
        return None

    def q4(self, held: list[dict]) -> list[dict]:
        within = self.plan["analysis"]["within"]
        groups = {}
        for h in held:
            g = self.group_of(h)
            if g is None or not h["instances"]:
                continue
            for device in (h["device"], "all"):
                groups.setdefault((h["variant"], device, g), []).append(h)
        rows = []
        for (variant, device, g), members in sorted(groups.items()):
            for source in ("registry", "c1"):
                rows.append({"variant": variant, "device": device, "group": g, "prediction": source,
                             **ratio_stats([m[f"{source}_ratio"] for m in members], within)})
        return rows

    def v4_inputs(self) -> dict:
        """Inputs of variant V4 of part A (PLAN-C.md): sustained bandwidth and fp8 efficiency per device."""
        out = {}
        for device in ("h100", "h200", "b200"):
            if device not in self.devices():
                continue
            bw = self.sustained(device)
            rates = self.gemm_rates(device, "fp8")
            reg = self.registry.peak_flops(device, "fp8")
            eta = across([r / reg for r in rates.values()])
            out[device] = {"bandwidth_gbs": bw["median"] / 1e9, "efficiency": eta["median"],
                           "instances": min(bw["n"], eta["n"])}
        return out

    def flags(self) -> list[dict]:
        rows = []
        for info in self.instances:
            mine = [o for o in self.obs if o["instance"] == info["instance"] and "flagged" in o]
            seen = [o for o in mine if o.get("samples")]
            caps = [o["power_cap_share"] for o in seen if math.isfinite(o.get("power_cap_share", math.nan))]
            gpu_timed = [o for o in mine if o.get("mode") in ("graph", "events")]
            rows.append({"instance": info["instance"], "device": info["device"], "provider": info["provider"],
                         "cloud": info["cloud"], "gpu_hash": info["gpu_hash"], **info["env"],
                         "timed_points": len(mine), "points_with_telemetry": len(seen),
                         "flagged_share": sum(o["flagged"] is True for o in mine) / len(mine) if mine else math.nan,
                         "unknown_share": sum(o["flagged"] is None for o in mine) / len(mine) if mine else math.nan,
                         "power_cap_share_mean": statistics.fmean(caps) if caps else math.nan,
                         "kernel_time_missing_share": (sum(not math.isfinite(o.get("kernel_s", math.nan))
                                                           for o in gpu_timed) / len(gpu_timed))
                         if gpu_timed else math.nan,
                         "temp_c_max": max((o["temp_c_max"] for o in seen if math.isfinite(o["temp_c_max"])),
                                           default=math.nan)})
        return rows

    def per_instance(self) -> list[dict]:
        """Every instance's value of the main quantities (PLAN-C.md: every instance's value is reported)."""
        rows = []
        info = {i["instance"]: i for i in self.instances}
        flags = {r["instance"]: r for r in self.flags()}

        def add(variant, device, inst, quantity, detail, value):
            rows.append({"variant": variant, "device": device, "instance": inst,
                         "provider": info[inst]["provider"], "cloud": info[inst]["cloud"],
                         "quantity": quantity, "detail": detail, "value": value,
                         "flagged_share": flags[inst]["flagged_share"], "unknown_share": flags[inst]["unknown_share"],
                         "power_cap_share_mean": flags[inst]["power_cap_share_mean"]})

        size = self.plan["bandwidth"]["sustained"]["touched_bytes_log2"]
        for variant in VARIANTS:
            for device in self.devices():
                for kernel in self.plan["bandwidth"]["kernels"]:
                    pid = f"bw/{kernel}/2^{size}"
                    point = self.points[device][pid]
                    for inst, t in sorted(self.dev[variant].get((device, pid), {}).items()):
                        add(variant, device, inst, "bandwidth_gbs", f"{kernel}/2^{size}", point["bytes"] / t / 1e9)
                for precision in grid.device_precisions(self.plan, device, self.plan["gemm_square"]["precisions"]):
                    reg = self.registry.peak_flops(device, precision)
                    _, fallback = self.registry.rate_key(device, precision)
                    for inst, rate in sorted(self.gemm_rates(device, precision, variant).items()):
                        add(variant, device, inst, "square_gemm_tflops", precision, rate / 1e12)
                        if not fallback:
                            add(variant, device, inst, "eta", precision, rate / reg)
                for model_key in self.plan["models"]:
                    for precision in grid.device_precisions(self.plan, device, ["fp16", "bf16", "fp8"]):
                        for matrix in self.plan["gemm_shapes"]["matrices"]:
                            fits = self.knee_fits(variant, device, model_key, matrix, precision)
                            for inst, fit in fits.items():
                                add(variant, device, inst, "knee_m", f"{model_key}/{matrix}/{precision}",
                                    fit["knee_m"])
        return rows

    def timing_check(self) -> list[dict]:
        """Each point's median against its profiler device time, and the second method where it ran.

        probe_s is the graph probe's device time, present where the profiler recorded no kernel
        (the B300 under gVisor). It picked the method there, so it is reported beside kernel_s.
        """
        rows = []
        for o in self.obs:
            if o.get("error") or o.get("skipped") or o.get("mode") in (None, "babelstream", "cpu"):
                continue
            kernel_s = o.get("kernel_s", math.nan)
            alt = o.get("alt") or {}
            rows.append({"device": o["device"], "instance": o["instance"], "pass": o["pass"],
                         "point_id": o["point_id"], "mode": o["mode"], "median_s": o["median_s"],
                         "kernel_s": kernel_s,
                         "median_over_kernel": o["median_s"] / kernel_s if kernel_s and math.isfinite(kernel_s)
                         else math.nan,
                         "probe_s": o.get("probe_s", math.nan),
                         "alt_mode": alt.get("mode", ""), "alt_median_s": alt.get("median_s", math.nan),
                         "alt_error": alt.get("error", "")})
        return rows

    def problems(self) -> list[dict]:
        rows = []
        for o in self.obs:
            if o.get("error") or o.get("skipped"):
                rows.append({"device": o["device"], "instance": o["instance"], "pass": o["pass"],
                             "point_id": o["point_id"], "error": o.get("error") or "",
                             "skipped": o.get("skipped") or ""})
        return rows


# ----------------------------------------------------------------------------- frozen predictions
def check_registry_predictions(plan: dict, registry, pred_dir: Path) -> None:
    frozen = list(csv.DictReader(open(pred_dir / "predictions_registry.csv", encoding="utf-8")))
    fresh = predict_c.predictions(plan, registry)
    if len(frozen) != len(fresh):
        raise SystemExit(f"{len(frozen)} frozen predictions, {len(fresh)} recomputed")
    for old, new in zip(frozen, fresh, strict=True):
        if old["device"] != new["device"] or old["point_id"] != new["point_id"]:
            raise SystemExit(f"prediction order differs at {old['point_id']}")
        a, b = float(old["time_s"]), new["time_s"]
        if abs(a - b) > 1e-8 * max(abs(a), abs(b)):
            raise SystemExit(f"prediction {old['device']} {old['point_id']} differs: {a} vs {b}")


def write(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0])
    for row in rows[1:]:
        fields += [k for k in row if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in row.items()})


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4):
        print(__doc__, file=sys.stderr)
        return 2
    plan = grid.load_plan()
    registry = predict_c.Registry(plan)
    pred_dir, out = Path(argv[1]), Path(argv[2])
    runs_dir = Path(argv[3]) if len(argv) == 4 else launchlib.RUNS_DIR
    check_registry_predictions(plan, registry, pred_dir)
    observations, instances = load_observations(plan, runs_dir)
    if not instances:
        raise SystemExit(f"no counted session in {runs_dir}")
    a = Analysis(plan, registry, observations, instances)
    out.mkdir(parents=True, exist_ok=True)
    held = a.held_out()
    knee_rows = a.knees()
    write(out / "bandwidth.csv", a.bandwidth())
    write(out / "eta.csv", a.eta())
    write(out / "held_out.csv", held)
    write(out / "knees.csv", knee_rows)
    labels = a.labels(knee_rows, held)
    write(out / "labels.csv", labels)
    write(out / "label_summary.csv", a.label_summary(labels))
    write(out / "sustained.csv", a.sustained_table())
    write(out / "q4.csv", a.q4(held))
    write(out / "instances.csv", a.flags())
    write(out / "per_instance.csv", a.per_instance())
    write(out / "timing_check.csv", a.timing_check())
    write(out / "problems.csv", a.problems())
    (out / "v4_inputs.json").write_text(json.dumps(a.v4_inputs(), indent=1, sort_keys=True) + "\n")
    print(f"{len(instances)} instances, {len(observations)} observations, results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
