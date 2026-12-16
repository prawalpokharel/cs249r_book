#!/usr/bin/env python3
"""Analyze the follow-up TP decode test (paper/data/gpu-tp-followup/) by its declared rules.

    python paper/scripts/tp_followup/analyze.py            # write the CSVs and print the report
    python paper/scripts/tp_followup/analyze.py --check    # fail if a written CSV differs

Inputs in the data folder: plan.json, predictions.csv, and runs/<name>/ from measure.py
(manifest.json, trials.jsonl, spans.jsonl, profiles.jsonl). The decode step of a trial,
the good-trial filter and the first test's Q1 rule are imported from the first test's
analysis and not changed.

Per configuration and run:

* ITL: mean decode step over good timed trials (at least ``min_good_trials``).
* T: span period, the mean over good span generations (at least ``min_span_generations``).
* Gm: per decode step the minimum over ranks of the forward span X - L, mean over steps
  and generations.
* Go = Gt + Gp: GPU busy time outside the forward from the configuration's profile. A
  control configuration takes it from the base configuration of the same engine.
* W: the time the GPU waits for the graph launch call (README, change 12). It is the call's
  part of Gm in the span generations (``measure.span_summary``), times the share of the call
  with the GPU idle in the profile.
* G = Gm + Go and H = T - G, all from the span generations. H + W is H with the wait counted
  as host time. H exists only when T is within
  ``t_gate`` of the client's step time for the same generations (``client_ms``).
* Level check: Gm within ``level_tolerance`` of the profile's forward span, first kernel
  start to last kernel end of the graph replay (per step the minimum over ranks, like
  Gm). The forward busy time leaves out the idle gaps between kernels inside the graph,
  which X - L contains, so it is reported and not used here.

Bootstrap: ``bootstrap`` draws per configuration and run. Trials are resampled for ITL.
Span generations are resampled for T, Gm and the launch time together. F1 and the device gap
add a declared error of H and G (``level_errors``). Profile times enter as measured. Each configuration's
draws use their own generator seeded from the plan seed, the run and the configuration.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path.insert(0, str(SCRIPTS))
import analyze_tp_decode as first  # noqa: E402  (the first test's analysis, imported and not changed)
import gpu_energy_protocol as protocol  # noqa: E402

DATA = SCRIPTS.parent / "data" / "gpu-tp-followup"
MANIFEST_SCHEMA = "mlsysim-tp-followup-manifest/1"
RECORD_SCHEMA = "mlsysim-tp-followup-trial/1"
FILES = ("trials.jsonl", "spans.jsonl", "profiles.jsonl")
OUTPUTS = ("steps.csv", "host_share.csv", "controls.csv", "device_gap.csv", "versions.csv", "anchors.csv",
           "profiles.csv", "first_test.csv", "report.txt")
F1_DEGREES = (2, 4, 8)
GAP_PODS = ("A100", "H200")
DESCRIPTIVE_PODS = ("H100-B",)  # F1 reports its decomposition with no verdict
REFERENCE_POD = "H100-A"
# A span generation is slow when its host time exceeds its configuration's median by this much in total.
SLOW_GENERATION_S = 0.1
NO_VERDICT = "no verdict"
NOT_RUN = "not run"


# --------------------------------------------------------------------------- loading


def _prefix(path: Path, size: int | None) -> bytes:
    data = path.read_bytes()
    return data if size is None else data[:size]


def _jsonl(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def load_run(run_dir: Path, plan: dict, plan_sha: str) -> tuple[dict | None, list[str], list[str]]:
    """(run, problems, notes). A run with problems is not used."""
    path = run_dir / "manifest.json"
    if not path.exists():
        return None, ["manifest.json missing"], []
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        return None, [f"manifest.json unreadable: {error}"], []
    problems, notes = [], []
    if manifest.get("schema") != MANIFEST_SCHEMA:
        problems.append(f"manifest schema {manifest.get('schema')!r}")
    if manifest.get("aborted"):
        problems.append("the run refused to measure: " + "; ".join(manifest["aborted"]))
    if manifest.get("plan_sha256") != plan_sha:
        problems.append("plan hash differs from plan.json")
    if manifest.get("pod_type") not in plan["pod_types"]:
        problems.append(f"unknown pod type {manifest.get('pod_type')!r}")
    if not isinstance(manifest.get("run"), int) or manifest["run"] < 1:
        problems.append(f"bad run index {manifest.get('run')!r}")
    if not manifest.get("finished_utc"):
        notes.append("the run did not finish; configurations it did not reach have no data")
    hashes, sizes = manifest.get("files_sha256") or {}, manifest.get("files_bytes") or {}
    contents = {}
    for name in FILES:
        file = run_dir / name
        digest, size = hashes.get(name), sizes.get(name)
        if digest is None:
            contents[name] = []
            if file.exists() and file.stat().st_size:
                notes.append(f"{name} was written after the last manifest and is ignored")
            continue
        if not file.exists():
            problems.append(f"{name} missing")
            continue
        data = _prefix(file, size)
        if protocol.sha256_bytes(data) != digest:
            problems.append(f"{name} does not match its manifest hash")
            continue
        if size is not None and file.stat().st_size > size:
            notes.append(f"{name}: {file.stat().st_size - size} bytes after the last manifest are ignored")
        try:
            contents[name] = _jsonl(data)
        except ValueError as error:
            problems.append(f"{name} has a line that is not JSON: {error}")
    if "trials.jsonl" in contents:
        index = manifest.get("trials", [])
        records = contents["trials.jsonl"]
        if len(index) != len(records) or any(
                (i["config_id"], i["trial"]) != (r.get("config_id"), r.get("trial")) for i, r in zip(index, records)):
            problems.append("trials.jsonl does not match the manifest's trial index")
        if any(r.get("schema") != RECORD_SCHEMA for r in records):
            problems.append("a trial record has the wrong schema")
    if problems:
        return None, problems, notes
    run = {"name": run_dir.name, "pod_type": manifest["pod_type"], "run": manifest["run"], "manifest": manifest,
           "trials": contents["trials.jsonl"], "spans": contents["spans.jsonl"],
           "profiles": contents["profiles.jsonl"]}
    return run, [], notes


def load_runs(root: Path, plan: dict, plan_sha: str, predictions: dict
              ) -> tuple[list[dict], list[tuple[str, list[str]]], list[str]]:
    """The runs to use, the ones left out with the reason, and notes.

    A run index measured twice follows the README's repeat rule: the first run is used if it
    passed its checks, else the second, whatever the second shows.
    """
    runs, excluded, notes = [], [], []
    same = defaultdict(list)
    folder = root / "runs"
    for run_dir in sorted(p for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []:
        run, problems, run_notes = load_run(run_dir, plan, plan_sha)
        notes += [f"{run_dir.name}: {n}" for n in run_notes]
        if run is None:
            excluded.append((run_dir.name, problems))
            continue
        same[(run["pod_type"], run["run"])].append(run)
    for (pod, index), group in same.items():
        group.sort(key=lambda r: (r["manifest"].get("started_utc") or "", r["name"]))
        failed = run_problems(plan, collect(plan, group[:1])[(pod, index)], predictions) if len(group) > 1 else []
        used = group[1] if failed else group[0]
        runs.append(used)
        for run in group:
            if run is used:
                continue
            reason = (f"failed its checks and was repeated by {used['name']}: " + "; ".join(failed)
                      if failed and run is group[0] else f"repeats {used['name']} ({pod} run {index})")
            excluded.append((run["name"], [reason]))
    order = {name: pod["order"] for name, pod in plan["pod_types"].items()}
    runs.sort(key=lambda r: (order[r["pod_type"]], r["run"]))
    return runs, excluded, notes


# --------------------------------------------------------------------------- statistics


def cpu_key(name: str | None) -> str | None:
    """The model number in a CPU name ("8462Y+", "7742"), as the launcher matches hosts. Names from
    /proc/cpuinfo differ in case and wording between hosts with the same CPU."""
    found = re.search(r"(?<![\w.])(\d{4,5}[A-Z]{0,2}\+?)(?!\w)", (name or "").upper())
    return found.group(1) if found else None


def gpu_ids(manifest: dict) -> frozenset:
    """The UUIDs of a run's GPUs, which name its machine: two runs with the same eight had the same one."""
    return frozenset(g["uuid"] for g in manifest.get("gpus") or [] if isinstance(g, dict) and g.get("uuid"))


def machine_lines(plan: dict, runs: list[dict], first_runs: Path) -> list[str]:
    """Per pod type: whether its runs had the same GPUs, and which runs of the first test had them too."""
    earlier = {p.parent.name: gpu_ids(json.loads(p.read_text())) for p in sorted(first_runs.glob("*/manifest.json"))}
    lines = []
    for pod in plan["pod_types"]:
        ids = [(r["run"], gpu_ids(r["manifest"])) for r in runs if r["pod_type"] == pod]
        if not ids or not all(s for _, s in ids):
            continue
        same = "one run" if len(ids) == 1 else (
            "same machine in every run" if len({s for _, s in ids}) == 1 else "not the same machine in every run")
        found = [name for name, s in earlier.items() if s and any(s == mine for _, mine in ids)]
        lines.append(f"  {pod}: {same}; first-test runs on it: {', '.join(found) or 'none'}")
    return lines


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def interval(draws: list[float]) -> tuple[float, float]:
    draws = [d for d in draws if d is not None and not math.isnan(d)]
    if not draws:
        return math.nan, math.nan
    return first.percentile(draws, 0.025), first.percentile(draws, 0.975)


def wls_line(x: list[float], y: list[float], w: list[float]) -> tuple[float, float]:
    """Intercept and slope of y = a + b x by least squares with weights w."""
    sw = sum(w)
    sx = sum(wi * xi for wi, xi in zip(w, x))
    sy = sum(wi * yi for wi, yi in zip(w, y))
    sxx = sum(wi * xi * xi for wi, xi in zip(w, x))
    sxy = sum(wi * xi * yi for wi, xi, yi in zip(w, x, y))
    det = sw * sxx - sx * sx
    if det == 0:
        raise ValueError("the fit needs at least two distinct floors")
    return (sxx * sy - sx * sxy) / det, (sw * sxy - sx * sy) / det


def decompose(floor: list[float], step: list[float], h: list[float], g: list[float]) -> dict:
    """T, H and G on (1, floor) with weights 1 / T^2; a = a_H + a_G because the fits share design and weights."""
    w = [1.0 / (y * y) for y in step]
    a, b = wls_line(floor, step, w)
    a_h, b_h = wls_line(floor, h, w)
    a_g, b_g = wls_line(floor, g, w)
    return {"a": a, "b": b, "a_h": a_h, "b_h": b_h, "a_g": a_g, "b_g": b_g,
            "share": a_h / a if a else math.nan}


# --------------------------------------------------------------------------- per configuration and run


def _good_trials(records: list[dict], config: dict) -> tuple[list[dict], int]:
    """The first test's good-trial filter; a trial whose generation does not outlast its prefill is dropped."""
    out, dropped = [], 0
    for record in records:
        if record["config_id"] != config["id"] or record["warmup"] or record["status"] != "ok":
            continue
        if record.get("preemptions") not in (0, None):
            continue
        try:
            out.append(first.trial_decode(record, config))
        except (ValueError, KeyError, ZeroDivisionError):
            dropped += 1
    return out, dropped


def _seeded(plan: dict, run: dict, cid: str, what: str) -> random.Random:
    return random.Random(f"{plan['seed']}:{run['pod_type']}:{run['run']}:{cid}:{what}")


def base_of(plan: dict, config: dict) -> str | None:
    """The profiled configuration of the same engine, batch and lengths that a control takes Go from."""
    for c in plan["configs"]:
        if (c["profile"] and c["knob"]["kind"] == "none" and c["block"] != "controls"
                and all(c[k] == config[k] for k in ("pod_type", "version", "workload", "tp", "batch", "prompt_tokens",
                                                    "output_tokens", "max_model_len"))):
            return c["id"]
    return None


def missing_notes(run: dict, cid: str, detail: dict) -> list[str]:
    """Why a configuration has no data or less of it: failed trials, an engine that failed, or no record at all."""
    def last_line(text) -> str:
        return (str(text).strip().splitlines() or [""])[-1][:160]

    notes, records = [], [r for r in run["trials"] if r.get("config_id") == cid]
    failed = [r for r in records if r.get("status") != "ok"]
    if failed:
        notes.append(f"{len(failed)} failed trials, the last: {last_line(failed[-1].get('error') or 'no reason')}")
    engine = detail.get("engine") or {}
    if engine.get("error"):
        notes.append("engine failed: " + last_line(engine["error"]))
    if engine.get("probe_problems"):
        notes.append("probe check failed: " + last_line(engine["probe_problems"]))
    if not records:
        notes.append("not measured in this run")
    return notes


def collect(plan: dict, runs: list[dict]) -> dict:
    """{(pod_type, run index): {config id: cell}} with point values and bootstrap draws."""
    rules, boot = plan["rules"], plan["rules"]["bootstrap"]
    out = {}
    for run in runs:
        details = {}
        for engine in run["manifest"].get("engines", []):
            for cid in engine.get("configs", []):
                details[cid] = {**engine.get("config_details", {}).get(cid, {}), "engine": engine}
        spans, profiles = defaultdict(list), {}
        for line in run["spans"]:
            spans[line.get("config_id")].append(line)
        for line in run["profiles"]:
            profiles[line.get("config_id")] = line
        cells = {}
        for config in plan["configs"]:
            if config["pod_type"] != run["pod_type"]:
                continue
            cid = config["id"]
            detail = details.get(cid, {})
            trials, dropped = _good_trials(run["trials"], config)
            cell = {"config": config, "run": run, "details": detail, "trials": len(trials), "dropped": dropped,
                    "slowed": sum(t["slowed"] for t in trials), "itl": None, "itl_draws": None, "t": None,
                    "t_draws": None, "client": None, "g_median": None, "h_median": None,
                    "gm": None, "gm_draws": None, "go": None, "g": None, "h": None, "h_draws": None,
                    "launch": None, "w": None, "w_draws": None, "wait_share": None,
                    "t_gate": None, "level": None, "fidelity": None, "notes": []}
            cell["notes"] += missing_notes(run, cid, detail)
            if detail.get("error"):
                cell["notes"].append("engine error: " + detail["error"].strip().splitlines()[-1][:160])
            if detail.get("knob_problems"):
                cell["notes"].append("knob: " + "; ".join(detail["knob_problems"]))
            if len(trials) >= rules["min_good_trials"]:
                steps = [t["step_ms"] for t in trials]
                cell["itl"] = statistics.fmean(steps)
                cell["itl_ci95"] = protocol.mean_ci95(steps)[1]
                cell["request_itl"] = mean(t["request_itl_ms"] for t in trials)
                cell["power_w_per_gpu"] = mean(t["power_w_per_gpu"] for t in trials)
                rng = _seeded(plan, run, cid, "itl")
                cell["itl_draws"] = [statistics.fmean(steps[rng.randrange(len(steps))] for _ in steps)
                                     for _ in range(boot)]
            elif trials or dropped:
                cell["notes"].append(f"{len(trials)} good trials, {rules['min_good_trials']} needed")
            good = [s for s in spans.get(cid, []) if "error" not in s and s.get("gm_ms") is not None]
            cell["span_generations"] = len(good)
            if len(good) >= rules["min_span_generations"]:
                gm = [s["gm_ms"] for s in good]
                ts = [s["t_ms"] for s in good]
                cell["t"] = statistics.fmean(ts)
                if all(s.get("client_ms") for s in good):
                    cell["client"] = statistics.fmean(s["client_ms"] for s in good)
                else:
                    cell["notes"].append("no client time for the span generations")
                cell["gm"] = statistics.fmean(gm)
                host_s = [(t - m) * s["decode_steps"] / 1000.0 for t, m, s in zip(ts, gm, good)]
                cell["slow"] = sum(x - statistics.median(host_s) >= SLOW_GENERATION_S for x in host_s)
                rng = _seeded(plan, run, cid, "gm")
                # T and Gm are drawn together, because H is their difference within a generation.
                picks = [[rng.randrange(len(gm)) for _ in gm] for _ in range(boot)]
                cell["gm_draws"] = [statistics.fmean(gm[i] for i in pick) for pick in picks]
                cell["t_draws"] = [statistics.fmean(ts[i] for i in pick) for pick in picks]
                launch = [s.get("launch_ms") for s in good]
                if None not in launch:
                    cell["launch"] = statistics.fmean(launch)
                counts = defaultdict(int)
                for s in good:
                    for rank, n in s.get("min_rank_counts", {}).items():
                        counts[rank] += n
                cell["min_rank"] = max(counts, key=counts.get) if counts else None
            elif spans.get(cid):
                cell["notes"].append(f"{len(good)} good span generations, {rules['min_span_generations']} needed")
            own = profiles.get(cid)
            source = own if config["profile"] else profiles.get(base_of(plan, config))
            summary = (source or {}).get("summary") or {}
            if cell["itl"] is not None and summary.get("outside_ms") is None:
                cell["notes"].append("no profile summary, so no Go, G or H" + (
                    f" ({summary['error']})" if summary.get("error") else ""))
            if summary.get("outside_ms") is not None:
                cell["go"], cell["go_tail"], cell["go_pre"] = (summary["outside_ms"], summary.get("outside_tail_ms"),
                                                               summary.get("outside_pre_ms"))
            if config["profile"] and summary:
                cell["profile"] = summary
                if cell["gm"] is not None and summary.get("forward_span_min_ms"):
                    cell["level_ratio"] = cell["gm"] / summary["forward_span_min_ms"]
                    cell["level"] = abs(cell["level_ratio"] - 1) <= rules["level_tolerance"]
                if cell["itl"] is not None and summary.get("period_ms"):
                    cell["fidelity"] = abs(summary["period_ms"] / cell["itl"] - 1) <= rules["profile_fidelity"]
            if cell["itl"] is not None and cell["t"] is not None:
                cell["t_over_itl"] = cell["t"] / cell["itl"]  # reported: the span run against the timed trials
            if cell["client"] is not None:
                cell["t_ratio"] = cell["t"] / cell["client"]
                cell["t_gate"] = abs(cell["t_ratio"] - 1) <= rules["t_gate"]
            if cell["gm"] is not None and cell["go"] is not None:
                cell["g"] = cell["gm"] + cell["go"]
                cell["g_median"] = statistics.median(gm) + cell["go"]  # medians: the recovery rule alone uses them
                if detail.get("knob_problems") is None and cell["itl"] is not None:
                    cell["notes"].append("no knob check recorded, so no H")
                if cell["t_gate"] and cell["itl_draws"] and detail.get("knob_problems") == []:
                    cell["h"] = cell["t"] - cell["g"]
                    cell["h_median"] = statistics.median(t - m for t, m in zip(ts, gm)) - cell["go"]
                    cell["h_draws"] = [t - (m + cell["go"]) for t, m in zip(cell["t_draws"], cell["gm_draws"])]
                cell["wait_share"] = summary.get("launch_wait_share")
                if cell["launch"] is not None and cell["wait_share"] is not None:
                    cell["w"] = cell["launch"] * cell["wait_share"]
                    if cell.get("level_ratio"):  # reported without a limit (README, "Level check")
                        cell["level_less_wait"] = cell["level_ratio"] * (1 - cell["w"] / cell["gm"])
                    cell["w_draws"] = [cell["wait_share"] * statistics.fmean(launch[i] for i in pick)
                                       for pick in picks]
            cells[cid] = cell
        out[(run["pod_type"], run["run"])] = cells
    return out


def find(cells: dict, **match) -> dict | None:
    for cell in cells.values():
        c = cell["config"]
        if all((c["knob"]["kind"] if k == "kind" else c["id"].rsplit("-", 1)[1] if k == "tag" else c[k]) == v
               for k, v in match.items()):
            return cell
    return None


# --------------------------------------------------------------------------- rules


# The GPU part of a step can run up to 2.4% faster in one configuration than in its repeat (L1 and the
# pilots). The GPU sleep's change in G may be off by this share of the baseline G on top of the tolerance.
GPU_SPEED_ALLOWANCE = 0.02


def level_errors(plan: dict, run: dict, cell: dict) -> tuple[list[float], list[float]]:
    """Per draw, an error of H against G and a change of G, for what resampling generations cannot show.

    The recovery rule accepts an H that is off by ``sleep_h_tolerance_ms`` and a G that moves by
    ``GPU_SPEED_ALLOWANCE``. Each limit is taken as two standard deviations of a normal error,
    drawn for each configuration and run.
    """
    rng = _seeded(plan, run, cell["config"]["id"], "level")
    sd_h, sd_g = plan["rules"]["sleep_h_tolerance_ms"] / 2, GPU_SPEED_ALLOWANCE * cell["g"] / 2
    boot = range(plan["rules"]["bootstrap"])
    return [rng.gauss(0.0, sd_h) for _ in boot], [rng.gauss(0.0, sd_g) for _ in boot]


def recovery(plan: dict, cells: dict, version: str = "v064", degrees: tuple[int, int] = (1, 8)) -> dict:
    """The recovery rule for one run: every injected delay and GPU sleep comes back where it should.

    It binds on vLLM 0.6.4 only. On 0.35.0 asynchronous scheduling can hide a delay, so the
    same rows are computed there and marked not required. ``degrees`` are the lower and upper
    TP degrees with controls. The worker delay is at the upper one. L1 uses (1, 2). H and G are
    medians over the span generations here, so one generation on a busy host cannot decide the rule.
    """
    rules = plan["rules"]
    binding = version == "v064"
    d, tol = rules["recovery_delay_ms"], rules["recovery_tolerance"]
    rows, ok = [], True
    for tp in degrees:
        common = dict(version=version, workload="llama31_8b", tp=tp, batch=1, output_tokens=512)
        base = find(cells, block="host", **common)
        again = find(cells, block="controls", tag="again", **common)
        hs = [c["h_median"] for c in (base, again) if c]
        gs = [c["g_median"] for c in (base, again) if c]
        baseline_h = statistics.fmean(hs) if len(hs) == 2 and None not in hs else None
        baseline_g = statistics.fmean(gs) if len(gs) == 2 and None not in gs else None
        knobs = [("drv1p0", "h", d, True), ("drv0p5", "h", 0.5, False)]
        if tp == degrees[-1]:
            knobs.append(("wrk1p0", "h", d, True))
        knobs.append(("sleep", "g", None, True))
        for tag, quantity, expected, required in knobs:
            required = required and binding
            cell = find(cells, block="controls", tag=tag, **common)
            row = {"version": version, "tp": tp, "control": tag, "required": required, "baseline_h_ms": baseline_h,
                   "baseline_g_ms": baseline_g}
            problems = list(cell["notes"]) if cell else ["configuration missing"]
            if cell and cell["config"]["knob"]["kind"] != "none" and cell["details"].get("knob_problems") is None:
                problems.append("no knob check recorded")
            if tag == "sleep":
                expected = (cell or {}).get("details", {}).get("sleep_ms")
                if not expected or expected <= 0:  # a zero length would make the row pass with nothing checked
                    problems.append(f"no measured sleep length ({expected})")
            row["expected_ms"] = expected
            if cell and cell["h_median"] is not None and baseline_h is not None:
                row["delta_h_ms"] = cell["h_median"] - baseline_h
            if cell and cell["g_median"] is not None and baseline_g is not None:
                row["delta_g_ms"] = cell["g_median"] - baseline_g
            change = row.get("delta_h_ms" if quantity == "h" else "delta_g_ms")
            if change is None:
                problems.append("no H or G for the control or its baseline (T gate, spans or profile)")
            elif expected:
                row["recovered"] = change / expected
                allowance = GPU_SPEED_ALLOWANCE * baseline_g if tag == "sleep" else 0.0
                row["speed_allowance_ms"] = allowance
                if abs(change - expected) > tol * expected + allowance:
                    problems.append(f"changed by {change:.3f} ms, expected {expected:.3f} ms")
            if tag == "sleep" and change is not None and row.get("delta_h_ms") is None:
                problems.append("no H for the GPU sleep or its baseline, so its effect on H is not checked")
            if tag == "sleep" and row.get("delta_h_ms") is not None and abs(row["delta_h_ms"]) >= rules[
                    "sleep_h_tolerance_ms"]:
                problems.append(f"H moved {row['delta_h_ms']:.3f} ms under the GPU sleep")
            row["pass"] = not problems
            row["problems"] = "; ".join(problems)
            if required and problems:
                ok = False
            rows.append(row)
    return {"pass": ok if binding else None, "rows": rows}


def host_share(plan: dict, cells: dict, predictions: dict, version: str, workload: str, batch: int,
               gates: bool) -> dict | None:
    """F1 for one run: the fits, the share a_H / a with its interval, the Q1 rule, and the verdict.

    The share is computed twice: with H, and with H + W (``_launch``), where W is the time the GPU
    waits for the graph launch call. A verdict needs both to agree.
    """
    rules = plan["rules"]
    members = [find(cells, block="main70b" if workload == "llama31_70b" else "host", version=version,
                    workload=workload, tp=tp, batch=batch, output_tokens=512) for tp in F1_DEGREES]
    if any(m is None for m in members):
        return None
    out = {"degrees": "|".join(str(k) for k in F1_DEGREES), "problems": []}
    floor = [float(predictions[m["config"]["id"]]["p0_floor_ms"]) for m in members]
    for m in members:
        k = m["config"]["tp"]
        if m["t_gate"] is not True:
            out["problems"].append(f"TP {k}: T gate " + ("failed" if m["t_gate"] is False else "has no data"))
        if m["level"] is not True:
            out["problems"].append(f"TP {k}: level check " + ("failed" if m["level"] is False else "has no data"))
    itl = [m["itl"] for m in members]
    out["itl_ms"] = "|".join("" if v is None else f"{v:.4f}" for v in itl)
    out["t_ms"] = "|".join("" if m["t"] is None else f"{m['t']:.4f}" for m in members)
    out["floor_ms"] = "|".join(f"{v:.4f}" for v in floor)
    if any(v is None for v in itl):
        out["problems"].append("no ITL at every degree")
        out["verdict"] = NO_VERDICT
        return out
    boot = [[m["itl_draws"][i] for m in members] for i in range(rules["bootstrap"])]
    q1 = first.q1_verdict(list(F1_DEGREES), floor, itl, boot)
    out.update({f"q1_{k}": v for k, v in q1.items()})
    out["q1_bound_binds"] = first._relative_ls([[1.0] * len(itl), floor], itl)[1] < 1.0
    if any(m["h"] is None for m in members):
        out["problems"].append("no H at every degree")
        out["verdict"] = NO_VERDICT
        return out
    point = decompose(floor, [m["t"] for m in members], [m["h"] for m in members], [m["g"] for m in members])
    out.update({k + ("" if k == "share" else "_ms"): v for k, v in point.items()})
    middle = decompose(floor, [m["h_median"] + m["g_median"] for m in members], [m["h_median"] for m in members],
                       [m["g_median"] for m in members])
    out["share_of_medians"] = middle["share"]  # reported: slow generations do not move it
    out["h_ms"] = "|".join(f"{m['h']:.4f}" for m in members)
    out["g_ms"] = "|".join(f"{m['g']:.4f}" for m in members)
    errors = [level_errors(plan, m["run"], m) for m in members]
    steps = [[m["t_draws"][i] + e[1][i] for m, e in zip(members, errors)] for i in range(rules["bootstrap"])]
    hosts = [[m["h_draws"][i] + e[0][i] for m, e in zip(members, errors)] for i in range(rules["bootstrap"])]
    draws = [decompose(floor, y, h, [a - b for a, b in zip(y, h)]) for y, h in zip(steps, hosts)]
    out["_draws"] = draws
    out["share_ci95_lo"], out["share_ci95_hi"] = interval([d["share"] for d in draws])
    out["a_ci95_lo"], out["a_ci95_hi"] = interval([d["a"] for d in draws])
    out["a_h_ci95_lo"], out["a_h_ci95_hi"] = interval([d["a_h"] for d in draws])
    threshold = rules["share_threshold"]

    def by_interval(low: float, high: float) -> str:
        return "mostly GPU" if high < threshold else "mostly host" if low > threshold else "undetermined"

    out["share_by_interval"] = by_interval(out["share_ci95_lo"], out["share_ci95_hi"])
    if any(m["w"] is None for m in members):
        out["problems"].append("no launch time at every degree")
        out["verdict"] = NO_VERDICT if gates else out["share_by_interval"]
        return out
    out["w_ms"] = "|".join(f"{m['w']:.4f}" for m in members)
    launch = [decompose(floor, y, [a + m["w_draws"][i] for a, m in zip(h, members)],
                        [b - a - m["w_draws"][i] for a, b, m in zip(h, y, members)])
              for i, (y, h) in enumerate(zip(steps, hosts))]
    point = decompose(floor, [m["t"] for m in members], [m["h"] + m["w"] for m in members],
                      [m["g"] - m["w"] for m in members])
    out["_draws_launch"], out["a_h_launch_ms"], out["share_launch"] = launch, point["a_h"], point["share"]
    out["share_launch_ci95_lo"], out["share_launch_ci95_hi"] = interval([d["share"] for d in launch])
    out["share_launch_by_interval"] = by_interval(out["share_launch_ci95_lo"], out["share_launch_ci95_hi"])
    if gates and out["problems"]:
        out["verdict"] = NO_VERDICT
    else:
        out["verdict"] = (out["share_by_interval"] if out["share_by_interval"] == out["share_launch_by_interval"]
                          else "undetermined")
    return out


def run_problems(plan: dict, cells: dict, predictions: dict) -> list[str]:
    """Why a run gets no F1 verdict: the T gate, the level check, the recovery rule, or missing data.

    It names the failed checks and never a share, so it can decide on a repeat before any result is read.
    """
    share = host_share(plan, cells, predictions, "v064", "llama31_8b", 1, gates=True)
    problems = list(share["problems"]) if share else ["the F1 configurations are not in the plan"]
    return problems + ([] if recovery(plan, cells)["pass"] else ["recovery rule failed"])


def common_verdict(verdicts: list[str], runs_needed: int) -> str:
    """The runs' common verdict. A run without one leaves the cell without one. Fewer
    runs than the plan's repeats, as when a pod type is left with one run, give "undetermined"."""
    if not verdicts or NO_VERDICT in verdicts:
        return NO_VERDICT
    if len(verdicts) < runs_needed:
        return "undetermined"
    return verdicts[0] if len(set(verdicts)) == 1 else "undetermined"


def device_gap(plan: dict, reference: dict, other: dict) -> dict:
    """Paired runs: the share of the difference in a that the difference in a_H explains.

    As in F1, it is computed with H and with H + W, and a verdict needs both to agree.
    """
    out = {"problems": []}
    for name, f1 in (("reference", reference), ("other", other)):
        if f1 is None or "_draws" not in f1:
            out["problems"].append(f"{name} run has no decomposition")
        elif f1["verdict"] == NO_VERDICT:
            out["problems"].append(f"{name} run failed its gates: " + "; ".join(f1["problems"]))
    if any("no decomposition" in p for p in out["problems"]):
        out["verdict"] = NO_VERDICT
        return out
    out["delta_a_ms"] = other["a_ms"] - reference["a_ms"]
    out["delta_a_h_ms"] = other["a_h_ms"] - reference["a_h_ms"]
    out["ratio"] = out["delta_a_h_ms"] / out["delta_a_ms"] if out["delta_a_ms"] else math.nan
    threshold = plan["rules"]["share_threshold"]
    verdicts = []
    for end in ("", "_launch"):
        if f"_draws{end}" not in reference or f"_draws{end}" not in other:
            out["problems"].append("a run has no launch time")
            break
        pairs = list(zip(reference[f"_draws{end}"], other[f"_draws{end}"]))
        da = [o["a"] - r["a"] for r, o in pairs]
        ratio = [(o["a_h"] - r["a_h"]) / d if d else math.nan for (r, o), d in zip(pairs, da)]
        if not end:
            out["delta_a_ci95_lo"], out["delta_a_ci95_hi"] = interval(da)
        elif out["delta_a_ms"]:
            out["ratio_launch"] = (other["a_h_launch_ms"] - reference["a_h_launch_ms"]) / out["delta_a_ms"]
        low, high = interval(ratio)
        out[f"ratio{end}_ci95_lo"], out[f"ratio{end}_ci95_hi"] = low, high
        verdicts.append("undetermined" if out["delta_a_ci95_lo"] <= 0 <= out["delta_a_ci95_hi"] else
                        "host explains the gap" if low >= threshold else
                        "host does not explain it" if high < threshold else "undetermined")
    out["verdict"] = (NO_VERDICT if out["problems"] else
                      verdicts[0] if len(set(verdicts)) == 1 else "undetermined")
    return out


# --------------------------------------------------------------------------- analysis


def _fmt(value):
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.6g}"
    if value is None:
        return ""
    return str(value)


def _csv(rows: list[dict], columns: list[str] | None = None) -> str:
    keys = columns or list(dict.fromkeys(k for r in rows for k in r if not k.startswith("_")))
    out = io.StringIO()
    writer = csv.DictWriter(out, keys, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _fmt(row.get(k)) for k in keys})
    return out.getvalue()


STEP_COLUMNS = ["id", "pod_type", "run", "version", "workload", "tp", "batch", "prompt_tokens", "output_tokens",
                "block", "knob", "knob_ms", "trials", "itl_ms", "itl_ci95_ms", "request_itl_ms", "span_generations",
                "slow_generations", "t_ms", "client_ms", "t_over_client", "t_over_itl", "t_gate", "gm_ms", "go_ms", "go_tail_ms",
                "go_pre_ms", "g_ms", "h_ms", "h_ci95_lo", "h_ci95_hi", "launch_ms", "launch_wait_share", "w_ms",
                "g_median_ms", "h_median_ms", "level_ratio", "level_less_wait", "level", "profile_fidelity", "min_rank", "slowed_trials",
                "cpu_loop_s", "cpu_model", "p0_floor_ms", "p2_composed_ms", "measured_over_p2", "notes"]


def analyze(root: Path) -> tuple[dict[str, str], str]:
    plan_path = root / "plan.json"
    plan = json.loads(plan_path.read_text())
    plan_sha = protocol.sha256_file(plan_path)
    predictions = {r["id"]: r for r in csv.DictReader(io.StringIO((root / "predictions.csv").read_text()))}
    runs, excluded, notes = load_runs(root, plan, plan_sha, predictions)
    data = collect(plan, runs)
    rules = plan["rules"]
    report = [f"runs used: {len(runs)}; excluded: {len(excluded)}"]
    report += [f"  excluded {name}: {'; '.join(p[:3])}" for name, p in excluded]
    report += [f"  note {n}" for n in notes]
    machines = machine_lines(plan, runs, root.parent / "gpu-tp-decode" / "runs")
    report += ["Machines, by the UUIDs of their GPUs:", *machines] if machines else []
    apart = [f"{pod} run {index} {cid} ({100 * (cell['t_over_itl'] - 1):+.1f}%)" for (pod, index), cells in data.items()
             for cid, cell in cells.items() if cell.get("t_over_itl") and abs(cell["t_over_itl"] - 1) > 0.01]
    if runs:
        report.append(f"span period more than 1% from the timed step: {len(apart)}" + "".join(f"\n  {a}" for a in apart))
        report.append(f"slow span generations ({SLOW_GENERATION_S} s or more over the configuration's median host time): "
                      + str(sum(cell.get("slow") or 0 for cells in data.values() for cell in cells.values()))
                      + " of " + str(sum(cell.get("span_generations") or 0 for cells in data.values()
                                         for cell in cells.values())))

    # ---- steps.csv: every configuration in every run
    step_rows = []
    for (pod, index), cells in data.items():
        for cid, cell in cells.items():
            c, pred = cell["config"], predictions[cid]
            lo, hi = interval(cell["h_draws"]) if cell["h_draws"] else (None, None)
            step_rows.append({
                "id": cid, "pod_type": pod, "run": index, "version": c["version"], "workload": c["workload"],
                "tp": c["tp"], "batch": c["batch"], "prompt_tokens": c["prompt_tokens"],
                "output_tokens": c["output_tokens"], "block": c["block"], "knob": c["knob"]["kind"],
                "knob_ms": c["knob"]["ms"], "trials": cell["trials"], "itl_ms": cell["itl"],
                "itl_ci95_ms": cell.get("itl_ci95"), "request_itl_ms": cell.get("request_itl"),
                "span_generations": cell.get("span_generations"), "slow_generations": cell.get("slow"),
                "t_ms": cell["t"],
                "client_ms": cell["client"], "t_over_client": cell.get("t_ratio"),
                "t_over_itl": cell.get("t_over_itl"), "t_gate": cell["t_gate"], "gm_ms": cell["gm"],
                "go_ms": cell["go"], "go_tail_ms": cell.get("go_tail"), "go_pre_ms": cell.get("go_pre"),
                "g_median_ms": cell["g_median"], "h_median_ms": cell["h_median"],
                "launch_ms": cell["launch"], "launch_wait_share": cell["wait_share"], "w_ms": cell["w"],
                "g_ms": cell["g"], "h_ms": cell["h"], "h_ci95_lo": lo, "h_ci95_hi": hi,
                "level_ratio": cell.get("level_ratio"),
                "level_less_wait": cell.get("level_less_wait"), "level": cell["level"], "profile_fidelity": cell["fidelity"],
                "min_rank": cell.get("min_rank"), "slowed_trials": cell["slowed"],
                "cpu_loop_s": (cell["details"].get("cpu_benchmark") or {}).get("seconds"),
                "cpu_model": (cell["run"]["manifest"].get("cpu_benchmark_start") or {}).get("cpu_model"),
                "p0_floor_ms": float(pred["p0_floor_ms"]), "p2_composed_ms": float(pred["p2_composed_ms"]),
                "measured_over_p2": None if cell["itl"] is None else cell["itl"] / float(pred["p2_composed_ms"]),
                "notes": " | ".join(cell["notes"])})

    # ---- controls.csv and the recovery rule (vLLM 0.6.4)
    control_rows, recovered = [], {}
    for (pod, index), cells in data.items():
        for version in plan["pod_types"][pod]["versions"]:
            result = recovery(plan, cells, version)
            if version == "v064":
                recovered[(pod, index)] = result
            control_rows += [{"pod_type": pod, "run": index, **row} for row in result["rows"]]

    # ---- host_share.csv (F1, and the descriptive 70B block)
    share_rows, f1 = [], {}
    report.append("F1 host share (vLLM 0.6.4, Llama-3.1-8B, batch 1, TP 2/4/8):")
    for pod in plan["pod_types"]:
        per_run = []
        for (p, index), cells in data.items():
            if p != pod:
                continue
            result = host_share(plan, cells, predictions, "v064", "llama31_8b", 1, gates=True)
            if result is None:
                continue
            if not recovered[(p, index)]["pass"]:
                result["problems"].append("recovery rule failed")
                if result.get("verdict") != NO_VERDICT:
                    result["verdict"] = NO_VERDICT
            if pod in DESCRIPTIVE_PODS:  # declared as descriptive
                result["verdict"] = "descriptive"
            f1[(pod, index)] = result
            per_run.append(result)
            share_rows.append({"pod_type": pod, "run": index, "cell": "f1", "workload": "llama31_8b", "batch": 1,
                               **result, "problems": "; ".join(result["problems"])})
        if per_run:
            verdict = "descriptive" if pod in DESCRIPTIVE_PODS else common_verdict(
                [r.get("verdict", NO_VERDICT) for r in per_run], plan["repeats"])
            shares = " ".join(
                (f"{r['share']:.3f} [{r['share_ci95_lo']:.3f}, {r['share_ci95_hi']:.3f}]" if "share" in r else "n/a")
                + (f", with the launch wait {r['share_launch']:.3f} [{r['share_launch_ci95_lo']:.3f}, "
                   f"{r['share_launch_ci95_hi']:.3f}]" if "share_launch" in r else "") for r in per_run)
            report.append(f"  {pod}: {verdict} (share by run: {shares})")
            share_rows.append({"pod_type": pod, "run": "all", "cell": "f1", "workload": "llama31_8b", "batch": 1,
                               "verdict": verdict})
        else:
            report.append(f"  {pod}: {NOT_RUN}")
            share_rows.append({"pod_type": pod, "run": "all", "cell": "f1", "workload": "llama31_8b", "batch": 1,
                               "verdict": NOT_RUN})
    for pod in ("H100-A", "H100-B"):
        for (p, index), cells in data.items():
            if p != pod:
                continue
            for version in plan["pod_types"][pod]["versions"]:
                for workload, batch in (("llama31_70b", 1), ("llama31_8b", 64)) + (
                        (("llama31_8b", 1),) if version == "v035" else ()):
                    result = host_share(plan, cells, predictions, version, workload, batch, gates=False)
                    if result is not None:
                        result["verdict"] = "descriptive"
                        share_rows.append({"pod_type": pod, "run": index, "cell": f"descriptive-{version}",
                                           "workload": workload, "batch": batch, **result,
                                           "problems": "; ".join(result["problems"])})

    # ---- device_gap.csv
    gap_rows = []
    report.append("Device gap (pairs by repeat index, against H100-A):")
    for pod in GAP_PODS:
        verdicts = []
        for (p, index), result in sorted(f1.items()):
            if p != pod or (REFERENCE_POD, index) not in data:
                continue  # no pair: H100-A has no run with this index, which leaves fewer pairs
            gap = device_gap(plan, f1.get((REFERENCE_POD, index)), result)
            verdicts.append(gap["verdict"])
            gap_rows.append({"pod_type": pod, "reference": REFERENCE_POD, "run": index, **gap,
                             "problems": "; ".join(gap["problems"])})
        ran = {p for p, _ in data}
        if verdicts:
            verdict = common_verdict(verdicts, plan["repeats"])
        else:  # runs on both sides but no common index leave no pair
            verdict = "undetermined" if {pod, REFERENCE_POD} <= ran else NOT_RUN
        gap_rows.append({"pod_type": pod, "reference": REFERENCE_POD, "run": "all", "verdict": verdict})
        report.append(f"  {pod}: {verdict} (by pair: {', '.join(verdicts) or 'none'})")
    # H100-A is on Vast.ai and the rest on RunPod, so the same gap against H100-B is shown too.
    for same_platform in DESCRIPTIVE_PODS:
        for (pod, index), result in sorted(f1.items()):
            if pod in GAP_PODS and (same_platform, index) in f1:
                gap = device_gap(plan, f1[(same_platform, index)], result)
                gap_rows.append({"pod_type": pod, "reference": same_platform, "run": index, **gap,
                                 "verdict": "descriptive", "problems": "; ".join(gap["problems"])})

    # ---- F2
    f2_values = [cells[rules["f2_config"]]["itl"] for (p, _), cells in data.items()
                 if p == REFERENCE_POD and rules["f2_config"] in cells and cells[rules["f2_config"]]["itl"]]
    hosts = {(r["manifest"].get("cpu_benchmark_start") or {}).get("cpu_model") for r in runs
             if r["pod_type"] == REFERENCE_POD}
    if f2_values:
        f2_mean = statistics.fmean(f2_values)
        within = abs(f2_mean / rules["f2_reference_ms"] - 1) <= rules["f2_tolerance"]
        declared = {cpu_key(h) for h in hosts} <= {cpu_key(m) for m in plan["hosts"][REFERENCE_POD]["cpu_models"]}
        verdict = (("pass" if within else "miss") if len(f2_values) >= plan["repeats"] else "undetermined") \
            if declared else "descriptive (H100-A ran on another CPU)"
        report.append(f"F2: {f2_mean:.3f} ms over {len(f2_values)} runs against {rules['f2_reference_ms']} ms: "
                      f"{verdict} ({100 * (f2_mean / rules['f2_reference_ms'] - 1):+.1f}%)")
    else:
        report.append("F2: no data")

    # ---- versions.csv (F3, H100-A)
    version_rows = []
    for config in plan["configs"]:
        if config["pod_type"] != REFERENCE_POD or config["version"] != "v064":
            continue
        twin = config["id"].replace("-v064-", "-v035-")
        old = [cells[config["id"]] for (p, _), cells in data.items() if p == REFERENCE_POD]
        new = [cells.get(twin) for (p, _), cells in data.items() if p == REFERENCE_POD]
        pairs = [(o, n) for o, n in zip(old, new) if n and o["itl"] is not None and n["itl"] is not None]
        row = {"v064_id": config["id"], "v035_id": twin, "workload": config["workload"], "tp": config["tp"],
               "batch": config["batch"], "prompt_tokens": config["prompt_tokens"],
               "output_tokens": config["output_tokens"], "tag": config["id"].rsplit("-", 1)[1], "runs": len(pairs)}
        if pairs:
            row["v064_itl_ms"] = statistics.fmean(o["itl"] for o, _ in pairs)
            row["v035_itl_ms"] = statistics.fmean(n["itl"] for _, n in pairs)
            row["ratio"] = row["v035_itl_ms"] / row["v064_itl_ms"]
            draws = [statistics.fmean(n["itl_draws"][i] for _, n in pairs)
                     / statistics.fmean(o["itl_draws"][i] for o, _ in pairs) for i in range(rules["bootstrap"])]
            row["ratio_ci95_lo"], row["ratio_ci95_hi"] = interval(draws)
            for name, side in (("v064", 0), ("v035", 1)):
                cells_ = [p[side] for p in pairs]
                for key in ("h", "g"):  # only the runs where both versions have it
                    both = [p[side][key] for p in pairs if p[0][key] is not None and p[1][key] is not None]
                    row[f"{name}_{key}_ms"], row[f"{key}_runs"] = mean(both), len(both)
                row[f"{name}_over_p2"] = row[f"{name}_itl_ms"] / float(predictions[cells_[0]["config"]["id"]][
                    "p2_composed_ms"])
        version_rows.append(row)
    for workload, batch in (("llama31_8b", 1), ("llama31_8b", 64), ("llama31_70b", 1)):
        for version in ("v064", "v035"):
            members = [c for c in plan["configs"] if c["pod_type"] == REFERENCE_POD and c["version"] == version
                       and c["workload"] == workload and c["batch"] == batch and c["output_tokens"] == 512
                       and c["block"] in ("host", "main70b") and c["tp"] > 1]
            if len(members) != 3:
                continue
            floor = [float(predictions[c["id"]]["p0_floor_ms"]) for c in members]
            degrees = [c["tp"] for c in members]
            per_run, verdicts = [], []
            # The first test's Q1 rule, run by run with that run's bootstrap draws; the verdict is the runs' common one.
            # A run without an ITL at every degree has no verdict, so the cell has none.
            for (p, index), cells in data.items():
                if p != REFERENCE_POD:
                    continue
                group = [cells[c["id"]] for c in members]
                if version == "v035" and all(g["itl"] is None for g in group):
                    continue  # F3 uses the runs that have 0.35.0
                if any(g["itl"] is None for g in group):
                    verdicts.append(NO_VERDICT)
                    continue
                boot = [[g["itl_draws"][i] for g in group] for i in range(rules["bootstrap"])]
                per_run.append(first.q1_verdict(degrees, floor, [g["itl"] for g in group], boot))
                verdicts.append(per_run[-1]["verdict"])
            row = {"v064_id": f"q1-{version}-{workload}-b{batch}", "workload": workload, "batch": batch,
                   "tag": f"q1 {version}", "runs": len(per_run), "q1_verdict": common_verdict(verdicts, plan["repeats"]) if verdicts else NOT_RUN,
                   "q1_verdict_by_run": "|".join(verdicts)}
            for key in ("fixed_a_ms", "fixed_f", "fixed_max_rel_err", "proportional_max_rel_err", "fixed_a_ci95_lo",
                        "fixed_a_ci95_hi"):
                row[f"q1_{key}_by_run"] = "|".join(f"{r[key]:.6g}" for r in per_run)
            version_rows.append(row)

    # ---- anchors.csv (F4)
    anchor_rows = []
    for nim in plan["nim_anchors"]:
        row = {**nim}
        for version in plan["pod_types"][REFERENCE_POD]["versions"]:
            config = next((c for c in plan["configs"] if c["pod_type"] == REFERENCE_POD and c["version"] == version
                           and c["block"] == "anchor70b" and c["prompt_tokens"] == nim["prompt_tokens"]
                           and c["output_tokens"] == nim["output_tokens"]), None)
            if config is None:
                continue
            values = [cells[config["id"]]["itl"] for (p, _), cells in data.items() if p == REFERENCE_POD]
            values = [v for v in values if v is not None]
            row[f"{version}_id"] = config["id"]
            row[f"{version}_itl_ms"] = statistics.fmean(values) if values else None
            row[f"{version}_over_nim"] = row[f"{version}_itl_ms"] / nim["itl_ms"] if values else None
            row["p2_composed_ms"] = float(predictions[config["id"]]["p2_composed_ms"])
        anchor_rows.append(row)

    # ---- profiles.csv
    profile_rows = []
    for (pod, index), cells in data.items():
        for cid, cell in cells.items():
            summary = cell.get("profile")
            if not summary:
                continue
            row = {"id": cid, "pod_type": pod, "run": index, "itl_ms": cell["itl"], "fidelity": cell["fidelity"],
                   **{k: v for k, v in summary.items() if not isinstance(v, (dict, list))}}
            if cell["fidelity"]:
                for name, value in (summary.get("forward_categories_ms") or {}).items():
                    row[f"forward_{name}_ms"] = value
            profile_rows.append(row)

    # ---- first_test.csv: Host 8B and Main 70B on 0.6.4.post1 next to the same configuration in the first test
    first_rows = []
    earlier_path = root.parent / "gpu-tp-decode" / "summary.csv"
    earlier = ({r["id"]: r for r in csv.DictReader(io.StringIO(earlier_path.read_text()))}
               if earlier_path.exists() else {})
    for config in plan["configs"]:
        if config["version"] != "v064" or config["block"] not in ("host", "main70b"):
            continue
        values = [cells[config["id"]]["itl"] for (p, _), cells in data.items()
                  if p == config["pod_type"] and cells[config["id"]]["itl"] is not None]
        first_id = (f"{config['device'].lower()}-{config['workload'].replace('_', '-')}-tp{config['tp']}"
                    f"-default-b{config['batch']}")
        before = float(earlier[first_id]["itl_ms"]) if earlier.get(first_id, {}).get("itl_ms") else None
        itl = statistics.fmean(values) if values else None
        first_rows.append({"id": config["id"], "pod_type": config["pod_type"], "runs": len(values), "itl_ms": itl,
                           "first_test_id": first_id, "first_test_itl_ms": before,
                           "over_first_test": itl / before if itl and before else None})

    for (pod, index), result in recovered.items():
        if pod in plan["pod_types"] and "v064" in plan["pod_types"][pod]["versions"] and result["rows"]:
            failed = [f"TP {r['tp']} {r['control']}: {r['problems']}" for r in result["rows"]
                      if r["required"] and not r["pass"]]
            report.append(f"recovery {pod} run {index}: {'pass' if result['pass'] else 'FAIL'}"
                          + (" (" + "; ".join(failed) + ")" if failed else ""))
    loops = {}
    for pod in plan["pod_types"]:
        times = [(c["details"].get("cpu_benchmark") or {}).get("seconds") for (p, _), cells in data.items()
                 if p == pod for c in cells.values()]
        times = [t for t in times if t]
        if times:
            loops[pod] = statistics.median(times)
    if loops:
        report.append("CPU loop, median over configurations: " + ", ".join(f"{p} {t:.3f} s" for p, t in loops.items())
                      + (f". H100-B over H100-A: {loops['H100-B'] / loops['H100-A']:.3f}"
                         if {"H100-A", "H100-B"} <= set(loops) else ""))
    for (pod, index), cells in data.items():
        lost = [cid for cid, c in cells.items() if c["itl"] is None]
        if lost:
            report.append(f"no step time, {pod} run {index}: {len(lost)} of {len(cells)} configurations "
                          "(the reasons are in steps.csv, notes)")
    outputs = {
        "steps.csv": _csv(step_rows, STEP_COLUMNS),
        "host_share.csv": _csv(share_rows),
        "controls.csv": _csv(control_rows),
        "device_gap.csv": _csv(gap_rows),
        "versions.csv": _csv(version_rows),
        "anchors.csv": _csv(anchor_rows),
        "profiles.csv": _csv(profile_rows),
        "first_test.csv": _csv(first_rows),
        "report.txt": "\n".join(report) + "\n",  # F2, the excluded runs and the recovery rule are only here
    }
    return outputs, "\n".join(report)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--check", action="store_true", help="fail if a written CSV differs")
    args = parser.parse_args(argv)
    outputs, report = analyze(args.data)
    if args.check:
        stale = [n for n, text in outputs.items()
                 if not (args.data / n).exists() or (args.data / n).read_text() != text]
        if stale:
            print("stale: " + ", ".join(stale), file=sys.stderr)
            return 1
        return 0
    for name, text in outputs.items():
        (args.data / name).write_text(text)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
