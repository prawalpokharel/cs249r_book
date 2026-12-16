"""Tests for the follow-up TP decode test's analysis (paper/scripts/tp_followup/analyze.py).

Synthetic runs are written in measure.py's format from a known truth: per configuration
the host time H, the forward Gm and the outside GPU time Go, with ITL = H + Gm + Go. The
tests check each declared rule against answers worked out by hand, and that broken or
missing inputs are refused or reported. One test replays the first test's 20 runs
through the parts both analyses share.
"""

from __future__ import annotations

import copy
import csv
import importlib.util
import io
import json
import math
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLLOW = ROOT / "paper" / "scripts" / "tp_followup"
DATA = ROOT / "paper" / "data" / "gpu-tp-followup"
FIRST_DATA = ROOT / "paper" / "data" / "gpu-tp-decode"
NOISE = (0.0, 0.002, -0.002, 0.001, -0.001)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analysis = _load("tp_followup_analyze", FOLLOW / "analyze.py")
protocol = analysis.protocol
PREDICTIONS = {r["id"]: r for r in csv.DictReader(io.StringIO((DATA / "predictions.csv").read_text()))}


# --------------------------------------------------------------------------- synthetic runs


def default_truth(a_h: float = 0.8, a_g: float = 1.9, go: float = 0.3):
    """H constant over k, G = a_G + 1.1 floor(k) (f about 0.91); every control behaves as designed."""

    def truth(config: dict) -> dict:
        floor = float(PREDICTIONS[config["id"]]["p0_floor_ms"])
        h, g = a_h, a_g + 1.1 * floor
        kind, ms = config["knob"]["kind"], config["knob"]["ms"]
        sleep = 0.0
        if kind in ("driver_delay", "worker_delay"):
            h += ms
        if kind == "gpu_sleep":
            sleep = 1.0
        gm = g - go + sleep
        itl = h + gm + go
        return {"itl": itl, "gm": gm, "go": go, "t": itl, "span": gm, "sleep_ms": 1.0 if sleep else None}

    return truth


def tweak(truth, **changes):
    """Override fields of the truth for chosen configurations: changes = {config id: {field: value or fn}}."""

    def wrapped(config):
        values = truth(config)
        for key, value in changes.get(config["id"], {}).items():
            values[key] = value(values) if callable(value) else value
        return values

    return wrapped


def trial_record(config: dict, trial: int, warmup: bool, step_ms: float) -> dict:
    k, out = config["tp"], config["output_tokens"]
    prefill_s, units = 0.05, 2
    generate_s = prefill_s * units + step_ms / 1000.0 * (out - 1) * units
    state = [{"clock_event_reasons": 0}] * k

    def phase(t0, seconds, mj, extra=None):
        return {"t0": t0, "t1": t0 + seconds, "energy_mj_start": [0] * k, "energy_mj_end": [mj] * k,
                "state_start": state, "state_end": state, **(extra or {})}

    return {"schema": analysis.RECORD_SCHEMA, "config_id": config["id"], "trial": trial, "warmup": warmup,
            "tp": k, "version": config["version"], "status": "ok", "error": None, "preemptions": 0,
            "phases": {"idle": phase(0.0, 1.0, 50_000),
                       "prefill": phase(1.0, prefill_s, 1_000, {"units": 1, "output_tokens": 1}),
                       "generate": phase(2.0, generate_s, 200_000,
                                         {"units": units, "output_tokens": out, "request_itl_ms": step_ms})}}


def write_run(root: Path, plan: dict, pod: str, run: int, truth, cpu_model: str | None = None,
              name: str | None = None, trials: int = 5, generations: int = 10, edit=None) -> Path:
    run_dir = root / "runs" / (name or f"{pod.lower()}-run{run}")
    run_dir.mkdir(parents=True)
    records, spans, profiles, details = [], [], [], {}
    configs = [c for c in plan["configs"] if c["pod_type"] == pod]
    for config in configs:
        t = truth(config)
        records.append(trial_record(config, 0, True, t["itl"]))
        for i in range(trials):
            records.append(trial_record(config, i + 1, False, t["itl"] * (1 + NOISE[i % len(NOISE)])))
        for g in range(generations):
            busy = t.get("busy_ms", 0.0) if g == 1 else 0.0  # one generation on a busy host
            spans.append({"config_id": config["id"], "generation": g, "decode_steps": 511, "other_steps": 2,
                          "t_ms": t["t"] * (1 + NOISE[g % 5] / 2) + busy,
                          "client_ms": t.get("client", t["itl"]) * (1 + NOISE[g % 5] / 2) + busy,
                          "gm_ms": t["gm"] * (1 + NOISE[(g + 2) % 5]),
                          "launch_ms": t.get("launch", 0.2),
                          "min_rank_counts": {str(config["tp"] - 1): 511}})
        if config["profile"]:
            profiles.append({"config_id": config["id"], "first_step": 224, "steps": 64, "summary": {
                # Busy time is below the span by the idle gaps inside the graph, 8% here as at TP 8 in
                # the first test's traces. The level check must use the span.
                "steps": 64, "forward_span_min_ms": t["span"], "forward_busy_ms": t["span"] / 1.08,
                "outside_ms": t["go"], "outside_tail_ms": t["go"] * 0.8,
                "outside_pre_ms": t["go"] * 0.2, "period_ms": t["itl"],
                "launch_call_ms": 0.4, "launch_wait_ms": 0.4, "launch_wait_share": t.get("wait_share", 1.0),
                "forward_categories_ms": {"gemm": t["span"] * 0.6, "collective": t["span"] * 0.2}}})
        details[config["id"]] = {"knob_problems": [], "cpu_benchmark": {"seconds": 0.5},
                                 **({"sleep_ms": t["sleep_ms"]} if t.get("sleep_ms") else {})}
    if edit:  # lose or break data before it is hashed
        edit(records, spans, profiles, details)
    files = {}
    for file, lines in (("trials.jsonl", records), ("spans.jsonl", spans), ("profiles.jsonl", profiles)):
        data = "".join(json.dumps(x, sort_keys=True) + "\n" for x in lines).encode()
        (run_dir / file).write_bytes(data)
        files[file] = data
    cpu = cpu_model or plan["hosts"].get(pod, {}).get("cpu_models", ["Some CPU"])[0]
    manifest = {
        "schema": analysis.MANIFEST_SCHEMA, "pod_type": pod, "run": run,
        "plan_sha256": protocol.sha256_file(root / "plan.json"), "finished_utc": "2026-12-20T00:00:00Z",
        "cpu_benchmark_start": {"cpu_model": cpu, "seconds": 0.5},
        "engines": [{"configs": [c["id"] for c in configs], "config_details": details}],
        "files_sha256": {k: protocol.sha256_bytes(v) for k, v in files.items()},
        "files_bytes": {k: len(v) for k, v in files.items()},
        "trials": [{"line": i, "config_id": r["config_id"], "trial": r["trial"], "warmup": r["warmup"],
                    "status": r["status"]} for i, r in enumerate(records)],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    return run_dir


@pytest.fixture
def root(tmp_path):
    """A data folder with the follow-up plan (bootstrap cut to 400 draws) and its predictions."""
    plan = json.loads((DATA / "plan.json").read_text())
    plan["rules"]["bootstrap"] = 400
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    shutil.copy(DATA / "predictions.csv", tmp_path / "predictions.csv")
    return tmp_path


def plan_of(root: Path) -> dict:
    return json.loads((root / "plan.json").read_text())


def rows(outputs: dict, name: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(outputs[name])))


def f1_rows(outputs: dict, pod: str) -> dict:
    return {r["run"]: r for r in rows(outputs, "host_share.csv") if r["pod_type"] == pod and r["cell"] == "f1"}


def write_all(root: Path, truths: dict, runs=(1, 2)):
    plan = plan_of(root)
    for pod, truth in truths.items():
        for run in runs:
            write_run(root, plan, pod, run, truth if callable(truth) else truth[run])


# --------------------------------------------------------------------------- fits


def test_weighted_fit_is_the_first_tests_fixed_cost_fit():
    floor, itl = [10.0, 5.0, 2.5], [12.9, 7.6, 5.1]
    a, b = analysis.wls_line(floor, itl, [1 / y**2 for y in itl])
    a_first, f, _ = analysis.first.fit_fixed(floor, itl)
    assert f < 1 and a == pytest.approx(a_first, abs=1e-12) and b == pytest.approx(1 / f, rel=1e-12)
    parts = analysis.decompose(floor, itl, [0.8, 0.9, 1.0], [12.1, 6.7, 4.1])
    assert parts["a"] == pytest.approx(parts["a_h"] + parts["a_g"], abs=1e-12)
    with pytest.raises(ValueError):
        analysis.wls_line([1.0, 1.0], [2.0, 3.0], [1.0, 1.0])


# --------------------------------------------------------------------------- F1 and the device gap


def test_f1_verdicts_follow_the_share_interval(root):
    write_all(root, {"H100-A": default_truth(a_h=0.8, a_g=1.9), "A100": default_truth(a_h=2.4, a_g=0.6),
                     "H200": default_truth(a_h=1.3, a_g=1.3), "H100-B": default_truth()})
    outputs, report = analysis.analyze(root)
    h100, a100, h200 = f1_rows(outputs, "H100-A"), f1_rows(outputs, "A100"), f1_rows(outputs, "H200")
    assert float(h100["1"]["share"]) == pytest.approx(0.8 / 2.7, abs=0.01)
    assert float(h100["1"]["a_ms"]) == pytest.approx(2.7, abs=0.02)
    assert h100["all"]["verdict"] == "mostly GPU" and a100["all"]["verdict"] == "mostly host"
    assert h200["all"]["verdict"] == "undetermined"
    lo, hi = float(h200["1"]["share_ci95_lo"]), float(h200["1"]["share_ci95_hi"])
    assert lo < 0.5 < hi
    assert h100["1"]["q1_verdict"] == "fixed per-step cost" and h100["1"]["q1_bound_binds"] == "False"
    assert "H100-A: mostly GPU" in report and "A100: mostly host" in report
    h100b = f1_rows(outputs, "H100-B")  # section 6, F2: H100-B's 8B cell is descriptive
    assert h100b["all"]["verdict"] == "descriptive" and h100b["1"]["verdict"] == "descriptive" and h100b["1"]["share"]
    assert "H100-B: descriptive" in report
    assert all(r["pass"] == "True" for r in rows(outputs, "controls.csv") if r["required"] == "True")


def test_f1_needs_the_same_verdict_with_the_launch_wait(root):
    # H is 1.1 of 2.7 ms, so "mostly GPU". With a 0.6 ms launch wait it is 1.7, so "mostly host".
    def slow_launch(a_h, a_g, **more):
        truth = default_truth(a_h, a_g)
        return lambda config: {**truth(config), "launch": 0.6, **more}

    write_all(root, {"H100-A": slow_launch(1.1, 1.6), "A100": slow_launch(0.5, 2.2),
                     "H200": slow_launch(1.1, 1.6, wait_share=0.0)})
    outputs, report = analysis.analyze(root)
    h100, a100, h200 = (f1_rows(outputs, pod) for pod in ("H100-A", "A100", "H200"))
    assert h100["1"]["share_by_interval"] == "mostly GPU"
    assert h100["1"]["share_launch_by_interval"] == "mostly host"
    assert h100["1"]["verdict"] == "undetermined" and h100["all"]["verdict"] == "undetermined"
    assert float(h100["1"]["share_launch"]) == pytest.approx(1.7 / 2.7, abs=0.01)
    assert a100["all"]["verdict"] == "mostly GPU"  # 0.5 and 1.1 of 2.7 are both below half
    assert h200["all"]["verdict"] == "mostly GPU"  # the GPU starts at once, so the GPU waits for nothing
    assert float(h200["1"]["share_launch"]) == pytest.approx(float(h200["1"]["share"]), abs=1e-6)
    assert "with the launch wait" in report
    step = next(r for r in rows(outputs, "steps.csv") if r["id"] == _id("H100-A", 2) and r["run"] == "1")
    assert float(step["launch_ms"]) == pytest.approx(0.6) and float(step["w_ms"]) == pytest.approx(0.6)
    gm, level = float(step["gm_ms"]), float(step["level_ratio"])
    assert float(step["level_less_wait"]) == pytest.approx(level * (gm - 0.6) / gm) and step["level"] == "True"


def test_the_report_says_which_runs_shared_a_machine(root, tmp_path):
    plan = plan_of(root)
    first_run = tmp_path / "gpu-tp-decode-runs" / "h100-llama31-70b-1"
    first_run.mkdir(parents=True)
    gpus = {m: [{"uuid": f"GPU-{m}-{i}"} for i in range(8)] for m in ("one", "two")}
    (first_run / "manifest.json").write_text(json.dumps({"gpus": gpus["one"]}))
    runs = [{"pod_type": p, "run": i, "manifest": {"gpus": gpus[m]}}
            for p, i, m in (("H100-A", 1, "one"), ("H100-A", 2, "one"), ("A100", 1, "two"), ("A100", 2, "one"))]
    assert analysis.machine_lines(plan, runs, first_run.parent) == [
        "  H100-A: same machine in every run; first-test runs on it: h100-llama31-70b-1",
        "  A100: not the same machine in every run; first-test runs on it: h100-llama31-70b-1"]


def test_slow_generations_are_counted_and_leave_the_median_share(root):
    busy = _id("H100-A", 4)
    truth = tweak(default_truth(0.8, 1.9), **{busy: {"busy_ms": 1.0}})  # 1 ms in each of 511 steps is 0.5 s
    write_run(root, plan_of(root), "H100-A", 1, truth)
    outputs, report = analysis.analyze(root)
    step = {r["id"]: r for r in rows(outputs, "steps.csv")}
    assert step[busy]["slow_generations"] == "1" and step[_id("H100-A", 2)]["slow_generations"] == "0"
    row = f1_rows(outputs, "H100-A")["1"]
    assert float(row["share_of_medians"]) == pytest.approx(0.8 / 2.7, abs=0.005)
    assert float(row["share"]) != pytest.approx(float(row["share_of_medians"]), abs=0.002)
    assert "slow span generations" in report and "1 of 440" in report


def test_f1_without_a_launch_time_gets_no_verdict(root):
    def drop(records, spans, profiles, details):
        for span in spans:
            if span["config_id"] == _id("H100-A", 4):
                del span["launch_ms"]

    write_run(root, plan_of(root), "H100-A", 1, default_truth(), edit=drop)
    row = f1_rows(analysis.analyze(root)[0], "H100-A")["1"]
    assert row["verdict"] == "no verdict" and "no launch time" in row["problems"] and row["share"]


def test_the_share_interval_covers_the_declared_level_errors(root):
    write_run(root, plan_of(root), "H100-A", 1, default_truth(0.8, 1.9))
    row = f1_rows(analysis.analyze(root)[0], "H100-A")["1"]
    width = float(row["share_ci95_hi"]) - float(row["share_ci95_lo"])
    assert 0.06 < width < 0.25  # the generations alone give under 0.03


def test_device_gap_needs_the_same_verdict_with_the_launch_wait(root):
    # a_H 0.8 -> 1.1 of a 1.0 ms gap. A launch wait that is 0.6 ms longer on the A100 makes it 0.9.
    h100, a100 = default_truth(0.8, 1.9), default_truth(1.1, 2.6)
    write_all(root, {"H100-A": h100, "A100": lambda config: {**a100(config), "launch": 0.8}})
    gaps = {r["run"]: r for r in rows(analysis.analyze(root)[0], "device_gap.csv") if r["pod_type"] == "A100"}
    assert float(gaps["1"]["ratio"]) == pytest.approx(0.3, abs=0.03)
    assert float(gaps["1"]["ratio_launch"]) == pytest.approx(0.9, abs=0.03)
    assert gaps["all"]["verdict"] == "undetermined"


def test_device_gap_verdicts(root):
    # A100: a_H 0.8 -> 1.8, a_G 1.9 -> 2.1, so the host makes 1.0 of the 1.2 ms gap.
    # H200: a_H 0.8 -> 0.82, a_G 1.9 -> 1.5, so the host explains almost none of it.
    write_all(root, {"H100-A": default_truth(0.8, 1.9), "A100": default_truth(1.8, 2.1),
                     "H200": default_truth(0.82, 1.5)})
    gaps = {(r["pod_type"], r["run"]): r for r in rows(analysis.analyze(root)[0], "device_gap.csv")}
    assert float(gaps[("A100", "1")]["ratio"]) == pytest.approx(1.0 / 1.2, abs=0.02)
    assert gaps[("A100", "all")]["verdict"] == "host explains the gap"
    assert gaps[("H200", "all")]["verdict"] == "host does not explain it"


def test_the_gap_on_one_platform_is_shown_without_a_verdict(root):
    write_all(root, {"H100-A": default_truth(0.8, 1.9), "H100-B": default_truth(1.0, 1.9),
                     "A100": default_truth(1.8, 2.1)})
    gaps = {(r["reference"], r["run"]): r for r in rows(analysis.analyze(root)[0], "device_gap.csv")
            if r["pod_type"] == "A100"}
    assert gaps[("H100-A", "all")]["verdict"] == "host explains the gap"
    for run in ("1", "2"):
        assert gaps[("H100-B", run)]["verdict"] == "descriptive"
        assert float(gaps[("H100-B", run)]["ratio"]) == pytest.approx(0.8, abs=0.02)
    assert ("H100-B", "all") not in gaps


def test_device_gap_is_undetermined_when_a_does_not_differ(root):
    write_all(root, {"H100-A": default_truth(0.8, 1.9), "A100": default_truth(0.9, 1.8)})
    gaps = {(r["pod_type"], r["run"]): r for r in rows(analysis.analyze(root)[0], "device_gap.csv")}
    assert float(gaps[("A100", "1")]["delta_a_ci95_lo"]) < 0 < float(gaps[("A100", "1")]["delta_a_ci95_hi"])
    assert gaps[("A100", "all")]["verdict"] == "undetermined"


def test_a_pod_type_left_with_one_run_is_undetermined(root):
    # Section 9: a second failure leaves the pod type with one run, and its verdicts are "undetermined".
    plan = plan_of(root)
    write_all(root, {"H100-A": default_truth(0.8, 1.9)})
    truth = default_truth(1.8, 2.1)  # a share of 1.8 / 3.9, with a launch wait too short to change it
    write_run(root, plan, "A100", 1, lambda config: {**truth(config), "launch": 0.0})
    outputs, report = analysis.analyze(root)
    a100 = f1_rows(outputs, "A100")
    assert a100["1"]["verdict"] == "mostly GPU" and a100["all"]["verdict"] == "undetermined"
    gaps = {(r["pod_type"], r["run"]): r for r in rows(outputs, "device_gap.csv")}
    assert gaps[("A100", "1")]["verdict"] == "host explains the gap"
    assert gaps[("A100", "all")]["verdict"] == "undetermined"
    assert "A100: undetermined" in report


def test_f2_and_f3_with_one_good_run(root):
    plan = plan_of(root)
    truth = tweak(default_truth(), **{plan["rules"]["f2_config"]: {"itl": 11.6, "t": 11.6}})
    write_run(root, plan, "H100-A", 1, truth)
    write_run(root, plan, "H100-A", 2, truth, trials=3)  # too few trials: no ITL anywhere in run 2
    outputs, report = analysis.analyze(root)
    line = next(x for x in report.splitlines() if x.startswith("F2:"))
    assert "over 1 runs" in line and "undetermined" in line
    q1 = {r["v064_id"]: r for r in rows(outputs, "versions.csv")}["q1-v064-llama31_8b-b1"]
    assert q1["q1_verdict"] == "no verdict" and q1["runs"] == "1"


# --------------------------------------------------------------------------- gates


def _id(pod: str, tp: int, tag: str = "base", batch: int = 1, version: str = "v064") -> str:
    short = {"H100-A": "h100a", "H100-B": "h100b", "A100": "a100", "H200": "h200"}[pod]
    return f"{short}-{version}-llama31-8b-tp{tp}-b{batch}-128x512-{tag}"


def test_a_gpu_speed_change_between_trials_and_spans_leaves_h_alone(root):
    """The second L1: the GPU ran 0.2 ms faster in the span run than in the timed trials."""
    cid, faster = _id("A100", 4), {}
    for key in ("t", "gm"):
        faster[key] = lambda v, k=key: v[k] - 0.2
    faster["client"] = lambda v: v["itl"] - 0.2
    write_all(root, {"H100-A": default_truth(), "A100": {1: default_truth(), 2: tweak(default_truth(), **{cid: faster})}})
    outputs, _ = analysis.analyze(root)
    one, two = ([r for r in rows(outputs, "steps.csv") if r["id"] == cid and r["run"] == run][0] for run in "12")
    assert two["t_gate"] == "True" and float(two["t_over_itl"]) < float(one["t_over_itl"])
    assert float(two["t_over_client"]) == pytest.approx(float(two["t_ms"]) / float(two["client_ms"]), abs=1e-4)
    assert float(two["itl_ms"]) == pytest.approx(float(one["itl_ms"]))
    assert float(two["h_ms"]) == pytest.approx(float(one["h_ms"]), abs=1e-3)


def test_t_gate_failure_removes_one_runs_verdict(root):
    bad = tweak(default_truth(), **{_id("A100", 4): {"t": lambda v: v["itl"] * 1.02}})
    write_all(root, {"H100-A": default_truth(), "A100": {1: default_truth(2.4, 0.6), 2: bad}})
    outputs, _ = analysis.analyze(root)
    a100 = f1_rows(outputs, "A100")
    assert a100["1"]["verdict"] == "mostly host"
    assert a100["2"]["verdict"] == "no verdict" and "TP 4: T gate failed" in a100["2"]["problems"]
    assert a100["all"]["verdict"] == "no verdict"
    step = next(r for r in rows(outputs, "steps.csv") if r["id"] == _id("A100", 4) and r["run"] == "2")
    assert step["t_gate"] == "False" and step["h_ms"] == ""
    gap = {r["run"]: r for r in rows(outputs, "device_gap.csv") if r["pod_type"] == "A100"}
    assert gap["2"]["verdict"] == "no verdict" and gap["all"]["verdict"] == "no verdict"


def test_level_check_failure_removes_the_verdict(root):
    bad = tweak(default_truth(), **{_id("H200", 8): {"span": lambda v: v["gm"] / 1.08}})
    write_all(root, {"H200": bad}, runs=(1,))
    outputs, _ = analysis.analyze(root)
    row = f1_rows(outputs, "H200")["1"]
    assert row["verdict"] == "no verdict" and "TP 8: level check failed" in row["problems"]
    assert row["share_by_interval"] == "mostly GPU"  # the share is still reported


@pytest.mark.parametrize("control, change, message", [
    ("drv1p0", {"itl": lambda v: v["itl"] - 0.5, "t": lambda v: v["t"] - 0.5}, "changed by 0.500 ms, expected 1.000"),
    ("sleep", {"itl": lambda v: v["itl"] + 0.3, "t": lambda v: v["t"] + 0.3}, "H moved 0.300 ms"),
    ("wrk1p0", {"itl": lambda v: v["itl"] - 0.2, "t": lambda v: v["t"] - 0.2}, "changed by 0.80"),
])
def test_recovery_failures(root, control, change, message):
    tp = 1 if control == "sleep" else 8
    bad = tweak(default_truth(), **{_id("H200", tp, control): change})
    write_all(root, {"H200": bad}, runs=(1,))
    outputs, report = analysis.analyze(root)
    row = next(r for r in rows(outputs, "controls.csv") if r["control"] == control and r["tp"] == str(tp))
    assert row["pass"] == "False" and message in row["problems"]
    assert f1_rows(outputs, "H200")["1"]["verdict"] == "no verdict"
    assert "recovery H200 run 1: FAIL" in report


def test_recovery_reads_the_measured_sleep_length(root):
    # The GPU sleep came out at 1.2 ms on the pod; G rising by 1.2 ms passes, by 1.0 would not.
    truth = tweak(default_truth(), **{
        cid: {"gm": lambda v: v["gm"] + 0.2, "itl": lambda v: v["itl"] + 0.2, "t": lambda v: v["t"] + 0.2,
              "sleep_ms": 1.2} for cid in (_id("H200", 1, "sleep"), _id("H200", 8, "sleep"))})
    write_all(root, {"H200": truth}, runs=(1,))
    controls = rows(analysis.analyze(root)[0], "controls.csv")
    sleep = [r for r in controls if r["control"] == "sleep"]
    assert all(r["pass"] == "True" and float(r["expected_ms"]) == 1.2 for r in sleep)
    assert all(float(r["delta_g_ms"]) == pytest.approx(1.2, abs=0.01) for r in sleep)


@pytest.mark.parametrize("share, passes", [(0.01, True), (0.03, False)])
def test_the_gpu_sleep_allows_a_small_gpu_speed_change(root, share, passes):
    """The A100 pilot: the forward ran 1.6% slower under the sleep. 2% of G is allowed on top of the 10%."""
    slower = {key: (lambda v, k=key: v[k] + 0.1 + share * (v["gm"] - 1.0 + v["go"])) for key in ("itl", "t")}
    slower["gm"] = lambda v: v["gm"] + 0.1 + share * (v["gm"] - 1.0 + v["go"])
    write_all(root, {"A100": tweak(default_truth(), **{_id("A100", 1, "sleep"): slower})}, runs=(1,))
    row = next(r for r in rows(analysis.analyze(root)[0], "controls.csv")
               if r["control"] == "sleep" and r["tp"] == "1")
    assert (row["pass"] == "True") is passes, row
    assert abs(float(row["delta_h_ms"])) < 0.01


def test_one_generation_on_a_busy_host_does_not_fail_the_recovery_rule(root):
    """The H100-B pilot: one of ten generations had 1.6 ms more host time per step."""
    cid = _id("H200", 8, "drv1p0")
    write_all(root, {"H200": tweak(default_truth(), **{cid: {"busy_ms": 1.6}})}, runs=(1,))
    outputs, _ = analysis.analyze(root)
    row = next(r for r in rows(outputs, "controls.csv") if r["control"] == "drv1p0" and r["tp"] == "8")
    assert row["pass"] == "True" and float(row["delta_h_ms"]) == pytest.approx(1.0, abs=0.05)
    step = {r["id"]: float(r["h_ms"]) for r in rows(outputs, "steps.csv") if r["h_ms"]}
    assert step[cid] - step[_id("H200", 8)] == pytest.approx(1.16, abs=0.05)  # the results keep the mean


def test_controls_on_vllm_035_are_descriptive(root):
    bad = tweak(default_truth(), **{_id("H100-A", 8, "drv1p0", version="v035"): {"itl": lambda v: v["itl"] - 1.0,
                                                                                    "t": lambda v: v["t"] - 1.0}})
    write_all(root, {"H100-A": bad}, runs=(1,))
    outputs, _ = analysis.analyze(root)
    controls = rows(outputs, "controls.csv")
    hidden = next(r for r in controls if r["version"] == "v035" and r["control"] == "drv1p0" and r["tp"] == "8")
    assert hidden["required"] == "False" and hidden["pass"] == "False"
    assert f1_rows(outputs, "H100-A")["1"]["verdict"] == "mostly GPU"


def test_knob_problems_fail_the_control(root):
    write_all(root, {"H200": default_truth()}, runs=(1,))
    path = root / "runs" / "h200-run1" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["engines"][0]["config_details"][_id("H200", 8, "wrk1p0")]["knob_problems"] = ["rank 0: 9 delays"]
    path.write_text(json.dumps(manifest))
    outputs, _ = analysis.analyze(root)
    row = next(r for r in rows(outputs, "controls.csv") if r["control"] == "wrk1p0")
    assert row["pass"] == "False" and "knob: rank 0: 9 delays" in row["problems"]


def test_a_gpu_sleep_without_h_fails_its_control(root):
    # The sleep's own T gate fails, so it has G but no H, and its effect on H cannot be checked.
    bad = tweak(default_truth(), **{_id("A100", 8, "sleep"): {"t": lambda v: v["itl"] * 1.02}})
    write_all(root, {"A100": bad}, runs=(1,))
    outputs, _ = analysis.analyze(root)
    row = next(r for r in rows(outputs, "controls.csv") if r["control"] == "sleep" and r["tp"] == "8")
    assert row["delta_g_ms"] and not row["delta_h_ms"]
    assert row["pass"] == "False" and "its effect on H is not checked" in row["problems"]
    assert f1_rows(outputs, "A100")["1"]["verdict"] == "no verdict"


def test_knob_problems_on_a_base_configuration_remove_its_h(root):
    write_all(root, {"A100": default_truth(2.4, 0.6)}, runs=(1,))
    path = root / "runs" / "a100-run1" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["engines"][0]["config_details"][_id("A100", 4)]["knob_problems"] = ["engine step: 5 delays where none"]
    path.write_text(json.dumps(manifest))
    outputs, _ = analysis.analyze(root)
    step = next(r for r in rows(outputs, "steps.csv") if r["id"] == _id("A100", 4))
    assert step["itl_ms"] and not step["h_ms"] and "knob: engine step" in step["notes"]
    assert f1_rows(outputs, "A100")["1"]["verdict"] == "no verdict"


def test_a_device_gap_without_its_h100a_run_is_undetermined(root):
    plan = plan_of(root)
    write_run(root, plan, "H100-A", 1, default_truth(0.8, 1.9))
    write_all(root, {"A100": default_truth(1.8, 2.1)})
    gaps = {(r["pod_type"], r["run"]): r for r in rows(analysis.analyze(root)[0], "device_gap.csv")}
    assert gaps[("A100", "1")]["verdict"] == "host explains the gap" and ("A100", "2") not in gaps
    assert gaps[("A100", "all")]["verdict"] == "undetermined"


def test_first_test_comparison(tmp_path):
    root = tmp_path / "gpu-tp-followup"
    root.mkdir()
    plan = json.loads((DATA / "plan.json").read_text())
    plan["rules"]["bootstrap"] = 50
    (root / "plan.json").write_text(json.dumps(plan))
    shutil.copy(DATA / "predictions.csv", root / "predictions.csv")
    (tmp_path / "gpu-tp-decode").mkdir()
    (tmp_path / "gpu-tp-decode" / "summary.csv").write_text(
        "id,itl_ms\nh100-llama31-70b-tp8-default-b1,11.5\na100-llama31-8b-tp2-default-b64,10.0\n")
    write_all(root, {"H100-A": default_truth(), "A100": default_truth()}, runs=(1,))
    found = {r["id"]: r for r in rows(analysis.analyze(root)[0], "first_test.csv")}
    main, other = found[plan["rules"]["f2_config"]], found["a100-v064-llama31-8b-tp2-b64-128x512-base"]
    assert main["first_test_id"] == "h100-llama31-70b-tp8-default-b1" and main["first_test_itl_ms"] == "11.5"
    assert float(main["over_first_test"]) == pytest.approx(float(main["itl_ms"]) / 11.5, rel=1e-5)
    assert other["first_test_itl_ms"] == "10" and other["runs"] == "1"
    assert not any("-v035-" in i or "-again" in i for i in found) and found["h200-v064-llama31-8b-tp1-b1-128x512-base"][
        "runs"] == "0"
    assert len(found) == sum(c["version"] == "v064" and c["block"] in ("host", "main70b") for c in plan["configs"])


def test_a_zero_sleep_length_fails_the_sleep_control(root):
    write_all(root, {"H200": default_truth()}, runs=(1,))
    path = root / "runs" / "h200-run1" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["engines"][0]["config_details"][_id("H200", 8, "sleep")]["sleep_ms"] = 0.0
    path.write_text(json.dumps(manifest))
    outputs, _ = analysis.analyze(root)
    row = next(r for r in rows(outputs, "controls.csv") if r["control"] == "sleep" and r["tp"] == "8")
    assert row["pass"] == "False" and "no measured sleep length (0.0)" in row["problems"]
    assert f1_rows(outputs, "H200")["1"]["verdict"] == "no verdict"


# --------------------------------------------------------------------------- F2, F3, F4


@pytest.mark.parametrize("itl, cpu, verdict", [
    (11.6, None, "pass"), (12.0, None, "miss"), (11.5, "AMD EPYC 9654 96-Core Processor", "descriptive"),
    (11.6, "INTEL(R) XEON(R) PLATINUM 8462Y+", "pass"),  # the same CPU, named another way by another host
])
def test_f2(root, itl, cpu, verdict):
    plan = plan_of(root)
    truth = tweak(default_truth(), **{plan["rules"]["f2_config"]: {"itl": itl, "t": itl}})
    for run in (1, 2):
        write_run(root, plan, "H100-A", run, truth, cpu_model=cpu)
    _, report = analysis.analyze(root)
    line = next(x for x in report.splitlines() if x.startswith("F2:"))
    assert verdict in line and f"{itl:.3f} ms over 2 runs" in line


def test_f3_and_f4(root):
    plan = plan_of(root)
    base = default_truth()

    def truth(config):
        values = base(config)
        if config["block"] == "anchor70b":
            values.update(itl=20.0 if config["output_tokens"] == 200 else 16.0)
        if config["version"] == "v035":
            values.update(itl=values["itl"] * 0.8, t=values["itl"] * 0.8)
        return values

    for run in (1, 2):
        write_run(root, plan, "H100-A", run, truth)
    outputs, _ = analysis.analyze(root)
    versions = {r["v064_id"]: r for r in rows(outputs, "versions.csv")}
    row = versions[_id("H100-A", 8)]
    assert float(row["ratio"]) == pytest.approx(0.8, abs=1e-3)
    assert float(row["ratio_ci95_lo"]) < 0.8 < float(row["ratio_ci95_hi"])
    assert versions["q1-v064-llama31_8b-b1"]["q1_verdict"] == "fixed per-step cost"
    anchors = rows(outputs, "anchors.csv")
    assert float(anchors[0]["v064_over_nim"]) == pytest.approx(20.0 / 19.11, abs=1e-3)
    assert float(anchors[1]["v035_itl_ms"]) == pytest.approx(12.8, abs=0.01)


# --------------------------------------------------------------------------- inputs


def test_lost_data_is_explained_in_the_results(root):
    """Nothing disappears silently: failed trials, an empty profile and a missing knob check each leave a note."""
    def lose(records, spans, profiles, details):
        for r in records:
            if r["config_id"] == _id("A100", 4):
                r.update(status="failed", error="Traceback\nRuntimeError: boom")
        for p in profiles:
            if p["config_id"] == _id("A100", 8):
                p["summary"] = {"error": "fewer than two graph steps"}
        del details[_id("A100", 2)]["knob_problems"]

    write_run(root, plan_of(root), "A100", 1, default_truth(), edit=lose)
    outputs, report = analysis.analyze(root)
    step = {r["id"]: r for r in rows(outputs, "steps.csv")}
    for tp, words in ((4, "6 failed trials, the last: RuntimeError: boom"), (8, "fewer than two graph steps"),
                      (2, "no knob check recorded")):
        assert words in step[_id("A100", tp)]["notes"] and step[_id("A100", tp)]["h_ms"] == ""
    assert "no step time, A100 run 1: 1 of 17 configurations" in report
    assert f1_rows(outputs, "A100")["1"]["verdict"] == "no verdict"
    assert outputs["report.txt"] == report + "\n"


def test_missing_pod_types_and_gaps_are_reported_as_not_run(root):
    write_run(root, plan_of(root), "H100-A", 1, default_truth())
    outputs, report = analysis.analyze(root)
    assert f1_rows(outputs, "A100")["all"]["verdict"] == "not run" and "  A100: not run" in report
    assert {r["pod_type"]: r["verdict"] for r in rows(outputs, "device_gap.csv")} == {"A100": "not run", "H200": "not run"}
    write_run(root, plan_of(root), "A100", 2, default_truth())  # both ran, but no run index is shared
    gaps = {r["pod_type"]: r["verdict"] for r in rows(analysis.analyze(root)[0], "device_gap.csv")}
    assert gaps == {"A100": "undetermined", "H200": "not run"}


def test_version_h_compares_the_runs_where_both_versions_have_it(root):
    new = _id("H100-A", 4, version="v035")
    slow = default_truth(1.6, 1.9)
    write_run(root, plan_of(root), "H100-A", 1, default_truth())
    write_run(root, plan_of(root), "H100-A", 2, tweak(slow, **{new: {"t": lambda v: v["itl"] * 1.02}}))  # no H there
    row = {r["v035_id"]: r for r in rows(analysis.analyze(root)[0], "versions.csv")}[new]
    assert row["runs"] == "2" and row["h_runs"] == "1" and row["g_runs"] == "2"
    assert float(row["v064_h_ms"]) == pytest.approx(float(row["v035_h_ms"]), abs=0.02)


@pytest.mark.parametrize("without, verdict", [((2,), "undetermined"), ((1, 2), "not run")])
def test_f3_uses_the_runs_that_have_vllm_035(root, without, verdict):
    def drop(records, spans, profiles, details):
        for lines in (records, spans, profiles):
            lines[:] = [x for x in lines if "-v035-" not in x["config_id"]]

    for run in (1, 2):
        write_run(root, plan_of(root), "H100-A", run, default_truth(), edit=drop if run in without else None)
    q1 = {r["v064_id"]: r for r in rows(analysis.analyze(root)[0], "versions.csv")}
    assert q1["q1-v035-llama31_8b-b1"]["q1_verdict"] == verdict
    assert q1["q1-v064-llama31_8b-b1"]["q1_verdict"] not in ("undetermined", "not run", "no verdict")


def test_empty_data_folder_gives_headers_and_a_report(root):
    outputs, report = analysis.analyze(root)
    assert report.startswith("runs used: 0; excluded: 0") and "F2: no data" in report
    assert set(outputs) == set(analysis.OUTPUTS)
    assert outputs["steps.csv"].splitlines()[0].startswith("id,pod_type,run")


def test_broken_runs_are_excluded(root):
    plan = plan_of(root)
    good = write_run(root, plan, "H200", 1, default_truth())
    (root / "runs" / "empty").mkdir()
    changed = write_run(root, plan, "H200", 2, default_truth(), name="changed")
    spans = (changed / "spans.jsonl").read_text()
    (changed / "spans.jsonl").write_text(spans.replace('"generation": 0', '"generation": 9', 1))  # same size
    write_run(root, plan, "H200", 1, default_truth(), name="twin")
    stale = write_run(root, plan, "A100", 1, default_truth(), name="stale")
    manifest = json.loads((stale / "manifest.json").read_text())
    manifest["plan_sha256"] = "0" * 64
    (stale / "manifest.json").write_text(json.dumps(manifest))
    runs, excluded, _ = analysis.load_runs(root, plan, protocol.sha256_file(root / "plan.json"), PREDICTIONS)
    assert [r["name"] for r in runs] == [good.name]
    reasons = dict(excluded)
    assert reasons["empty"] == ["manifest.json missing"]
    assert reasons["changed"] == ["spans.jsonl does not match its manifest hash"]
    assert "repeats h200-run1" in reasons["twin"][0]
    assert reasons["stale"] == ["plan hash differs from plan.json"]


def _failing(truth):
    """A run whose driver delay did not come back, so its recovery rule fails."""
    def values(config):
        out = truth(config)
        if config["knob"]["kind"] == "driver_delay":
            out = {**out, "itl": out["itl"] + 0.5, "t": out["t"] + 0.5}
        return out
    return values


def test_a_run_that_failed_its_checks_is_replaced_by_its_one_repeat(root):
    plan = plan_of(root)
    for name, minute, truth in (("a-first", 0, _failing(default_truth())), ("b-repeat", 1, default_truth(0.9, 1.9)),
                                ("c-again", 2, default_truth(1.0, 1.9))):
        run_dir = write_run(root, plan, "H200", 1, truth, name=name)
        manifest = json.loads((run_dir / "manifest.json").read_text())
        manifest["started_utc"] = f"2026-12-20T00:0{minute}:00Z"
        (run_dir / "manifest.json").write_text(json.dumps(manifest))
    runs, excluded, _ = analysis.load_runs(root, plan, protocol.sha256_file(root / "plan.json"), PREDICTIONS)
    assert [r["name"] for r in runs] == ["b-repeat"]
    reasons = {name: problems[0] for name, problems in excluded}
    assert reasons["a-first"] == "failed its checks and was repeated by b-repeat: recovery rule failed"
    assert reasons["c-again"].startswith("repeats b-repeat")


def test_a_repeat_is_not_used_when_the_first_run_passed(root):
    plan = plan_of(root)
    write_run(root, plan, "H200", 1, default_truth(), name="a-first")
    write_run(root, plan, "H200", 1, default_truth(1.2, 1.5), name="b-repeat")
    runs, excluded, _ = analysis.load_runs(root, plan, protocol.sha256_file(root / "plan.json"), PREDICTIONS)
    assert [r["name"] for r in runs] == ["a-first"] and excluded[0][0] == "b-repeat"


def test_the_run_gate_names_failed_checks_and_no_result(root):
    plan = plan_of(root)
    gates = _load("tp_followup_l1_gates", FOLLOW / "l1_gates.py")
    write_run(root, plan, "H200", 1, default_truth(), name="good")
    write_run(root, plan, "H200", 2, _failing(default_truth()), name="bad")
    assert gates.gates(root, "good", "run")[0][1:] == (True, {"failed": []})
    name, ok, detail = gates.gates(root, "bad", "run")[0]
    assert not ok and detail == {"failed": ["recovery rule failed"]}


def test_the_run_gate_says_what_to_do_next(root, capsys):
    plan = plan_of(root)
    gates = _load("tp_followup_l1_gates", FOLLOW / "l1_gates.py")
    for minute, (name, truth) in enumerate((("first", _failing(default_truth())), ("repeat", _failing(default_truth())),
                                            ("other", default_truth()))):
        run_dir = write_run(root, plan, "H200", 2 if name == "other" else 1, truth, name=name)
        manifest = json.loads((run_dir / "manifest.json").read_text())
        manifest["started_utc"] = f"2026-12-20T00:0{minute}:00Z"
        (run_dir / "manifest.json").write_text(json.dumps(manifest))

    def said(job):
        code = gates.main([job, "--data", str(root), "--stage", "run"])
        return code, capsys.readouterr().out.splitlines()

    assert said("first") == (1, ["FAIL: the run's checks", "  recovery rule failed", "  repeat this run once on a new pod"])
    assert said("repeat") == (1, ["FAIL: the run's checks", "  recovery rule failed",
                                  "  this run already repeats first, so there is no further repeat"])
    assert said("other") == (0, ["pass: the run's checks", "  no repeat"])
    with pytest.raises(SystemExit, match="has no manifest"):
        gates.main(["mistyped", "--data", str(root), "--stage", "run"])
    assert not (root / "raw" / "mistyped").exists()


def test_lines_after_the_last_manifest_are_ignored(root):
    plan = plan_of(root)
    run_dir = write_run(root, plan, "H200", 1, default_truth())
    config = next(c for c in plan["configs"] if c["id"] == _id("H200", 2))
    with open(run_dir / "trials.jsonl", "a") as handle:
        handle.write(json.dumps(trial_record(config, 6, False, 99.0)) + "\n" + '{"config_id": "trunc')
    manifest = json.loads((run_dir / "manifest.json").read_text())
    del manifest["finished_utc"]
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    runs, excluded, notes = analysis.load_runs(root, plan, protocol.sha256_file(root / "plan.json"), PREDICTIONS)
    assert len(runs) == 1 and not excluded
    assert any("bytes after the last manifest are ignored" in n for n in notes)
    assert any("did not finish" in n for n in notes)
    outputs, _ = analysis.analyze(root)
    step = next(r for r in rows(outputs, "steps.csv") if r["id"] == _id("H200", 2))
    assert step["trials"] == "5" and float(step["itl_ms"]) < 10


def test_too_few_trials_or_generations_give_no_itl_or_h(root):
    plan = plan_of(root)
    write_run(root, plan, "H200", 1, default_truth(), trials=3, generations=7)
    outputs, _ = analysis.analyze(root)
    step = next(r for r in rows(outputs, "steps.csv") if r["id"] == _id("H200", 2))
    assert step["itl_ms"] == "" and step["h_ms"] == "" and step["gm_ms"] == ""
    assert "3 good trials, 4 needed" in step["notes"] and "7 good span generations, 8 needed" in step["notes"]
    assert f1_rows(outputs, "H200")["1"]["verdict"] == "no verdict"


def test_failed_trials_and_span_errors_are_skipped(root):
    plan = plan_of(root)
    run_dir = write_run(root, plan, "H200", 1, default_truth(), trials=6, generations=10)
    records = [json.loads(x) for x in (run_dir / "trials.jsonl").read_text().splitlines()]
    target = _id("H200", 2)
    mine = [r for r in records if r["config_id"] == target and not r["warmup"]]
    mine[0].update(status="failed", error="boom")
    mine[1]["preemptions"] = 3
    spans = [json.loads(x) for x in (run_dir / "spans.jsonl").read_text().splitlines()]
    for s in [s for s in spans if s["config_id"] == target][:2]:
        s.clear()
        s.update(config_id=target, error="ranks recorded different step counts")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    for name, lines in (("trials.jsonl", records), ("spans.jsonl", spans)):
        data = "".join(json.dumps(x, sort_keys=True) + "\n" for x in lines).encode()
        (run_dir / name).write_bytes(data)
        manifest["files_sha256"][name], manifest["files_bytes"][name] = protocol.sha256_bytes(data), len(data)
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    step = next(r for r in rows(analysis.analyze(root)[0], "steps.csv") if r["id"] == target)
    assert step["trials"] == "4" and step["span_generations"] == "8" and step["h_ms"] != ""


def test_outputs_are_deterministic(root):
    write_all(root, {"H100-A": default_truth(), "A100": default_truth(1.8, 2.1)})
    first_pass = analysis.analyze(root)
    assert analysis.analyze(root) == first_pass
    assert analysis.main(["--data", str(root)]) == 0
    assert analysis.main(["--data", str(root), "--check"]) == 0
    (root / "steps.csv").write_text("changed\n")
    assert analysis.main(["--data", str(root), "--check"]) == 1


# --------------------------------------------------------------------------- the first test's 20 runs


@pytest.mark.skipif(not any((FIRST_DATA / "runs").glob("*/trials.jsonl")),
                    reason="the first test's trials files are kept out of the repository and are not here")
def test_shared_parts_reproduce_the_first_tests_summaries():
    first = analysis.first
    plan_path = FIRST_DATA / "plan.json"
    plan = json.loads(plan_path.read_text())
    runs, excluded = first.load_runs(FIRST_DATA, plan, protocol.sha256_file(plan_path))
    assert len(runs) == 20 and not excluded
    data = first.collect(plan, runs)
    summary = {r["id"]: r for r in csv.DictReader(io.StringIO((FIRST_DATA / "summary.csv").read_text()))}
    predictions = {r["id"]: r for r in csv.DictReader(io.StringIO((FIRST_DATA / "predictions.csv").read_text()))}
    by_run, checked = {}, 0
    for config in plan["configs"]:
        names = sorted(data[config["id"]]["runs"]) if config["id"] in data else []
        if not names:
            continue
        means = []
        for name in names:
            run = next(r for r in runs if r["name"] == name)
            trials, dropped = analysis._good_trials(run["trials"], config)
            assert dropped == 0 and trials == data[config["id"]]["runs"][name]
            means.append(statistics_mean([t["step_ms"] for t in trials]))
            by_run[(config["id"], name)] = means[-1]
        expected = summary[config["id"]]["itl_ms_by_run"].split("|")
        assert [f"{m:.4f}" for m in means] == expected
        checked += 1
    assert checked >= 60
    # Q1's fixed cost a, run by run, from the new weighted fit wherever f <= 1 does not bind.
    scaling = [r for r in csv.DictReader(io.StringIO((FIRST_DATA / "tp_scaling.csv").read_text()))
               if r["floor"] == "p0_floor_ms" and r.get("fixed_a_ms_by_run")]
    compared = 0
    for row in scaling:
        degrees = [int(k) for k in row["tp"].split("|")]
        ids = [analysis.first.configs_id(row["device"], row["workload"], k, int(row["batch"])) for k in degrees]
        floor = [float(predictions[c]["p0_floor_ms"]) for c in ids]
        names = sorted(set.intersection(*(set(data[c]["runs"]) for c in ids)))
        for name, a_first, f in zip(names, row["fixed_a_ms_by_run"].split("|"), row["fixed_f_by_run"].split("|")):
            itl = [by_run[(c, name)] for c in ids]
            a, _ = analysis.wls_line(floor, itl, [1 / y**2 for y in itl])
            if float(f) < 1.0:
                assert float(f"{a:.6g}") == pytest.approx(float(a_first), rel=1e-5)
                compared += 1
    assert compared >= 10


def statistics_mean(values):
    return math.fsum(values) / len(values)


def test_plan_copy_is_independent(root):
    plan = plan_of(root)
    other = copy.deepcopy(plan)
    other["rules"]["bootstrap"] = 2000
    assert plan["rules"]["bootstrap"] == 400


# --------------------------------------------------------------------------- the first test's traces


def kineto_text(events: list[dict], rank: int | None) -> str:
    """A trace in the layout PyTorch writes: a header, then one event per block of lines."""
    header = '{\n  "schemaVersion": 1,\n'
    if rank is not None:
        header += f'  "distributedInfo": {{"backend": "nccl", "rank": {rank}, "world_size": 2}},\n'
    blocks = []
    for e in events:
        args = e.get("args")
        head = json.dumps({k: v for k, v in e.items() if k != "args"})[1:-1]
        block = "  {\n    " + head
        if args is not None:
            block += ',\n    "args": {\n      ' + json.dumps(args)[1:-1] + "\n    }"
        blocks.append(block + "\n  }")
    return header + '  "traceEvents": [\n' + ",\n".join(blocks) + "\n  ]\n}\n"


def test_reduced_traces_give_the_same_summary(tmp_path):
    import gzip

    spans = _load("tp_followup_first_spans", FOLLOW / "first_test_spans.py")
    from tests import tp_followup_fakes as fakes

    noise = [{"ph": "X", "cat": "cpu_op", "name": "aten::empty", "ts": 5.0, "dur": 1.0, "args": {"External id": 1}},
             {"ph": "i", "cat": "kernel", "name": "instant", "ts": 6.0}]
    full, reduced = [], []
    for rank in (0, 1):
        events = noise + fakes.trace_events(0.0, 30.0)
        source = tmp_path / f"source{rank}.json.gz"
        source.write_bytes(gzip.compress(kineto_text(events, rank).encode()))
        assert json.loads(gzip.decompress(source.read_bytes()))["traceEvents"] == events  # valid JSON
        whole = tmp_path / f"rank{rank}.json.gz"
        whole.write_bytes(source.read_bytes())
        full.append(whole)
        target = tmp_path / "reduced" / f"rank{rank}.json.gz"
        target.parent.mkdir(exist_ok=True)
        assert spans.reduce_trace(source, target) == rank
        kept = spans.profile_summary.load(target)
        assert all(e["cat"] != "cpu_op" and e["ph"] == "X" for e in kept) and len(kept) == len(events) - 2
        reduced.append(target)
    assert spans.profile_summary.summarize(reduced) == spans.profile_summary.summarize(full)
    assert spans.launch_to_kernel_us(reduced[0]) == pytest.approx(5.0)
    other = tmp_path / "other.json.gz"  # another layout: the whole file is read
    other.write_bytes(gzip.compress(json.dumps({"traceEvents": fakes.trace_events(0.0, 30.0)}).encode()))
    assert spans.reduce_trace(other, tmp_path / "other-reduced.json.gz") is None
    assert len(spans.profile_summary.load(tmp_path / "other-reduced.json.gz")) == len(fakes.trace_events(0.0, 30.0))


def _gpus(run_dir: Path, machine: str) -> None:
    path = run_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["gpus"] = [{"uuid": f"GPU-{machine}-{i}"} for i in range(8)]
    path.write_text(json.dumps(manifest))


def _other_run(root: Path, truth, machine: str = "b", name: str = "other-h200") -> Path:
    run_dir = write_run(root, plan_of(root), "H200", 1, truth, name=name)
    _gpus(run_dir, machine)
    (root / "other-runs").mkdir(exist_ok=True)
    return run_dir.rename(root / "other-runs" / name)


def test_a_run_on_another_machine_is_compared_and_changes_no_verdict(root):
    others = _load("tp_followup_other_machines", FOLLOW / "other_machines.py")
    plan = plan_of(root)
    for run in (1, 2):
        _gpus(write_run(root, plan, "H200", run, default_truth(0.8 + 0.1 * run, 1.9)), "a")
    before = analysis.analyze(root)[0]
    _other_run(root, default_truth(1.25, 1.9))
    assert analysis.analyze(root)[0] == before
    text, report = others.compare(root)
    table = {(r["quantity"], r["config"]): r for r in csv.DictReader(io.StringIO(text))}
    row = table[("a_h_ms", "f1")]
    assert float(row["run1"]) == pytest.approx(0.9, abs=0.02) and float(row["run2"]) == pytest.approx(1.0, abs=0.02)
    assert float(row["declared_spread"]) == pytest.approx(0.1, abs=0.005)
    assert float(row["other_minus_declared"]) == pytest.approx(0.3, abs=0.005)
    assert float(table[("h_ms", _id("H200", 4))]["other_minus_declared"]) == pytest.approx(0.3, abs=0.005)
    assert len([c for q, c in table if q == "t_ms"]) == len([c for c in plan["configs"] if c["pod_type"] == "H200"])
    assert "Checks: passed" in report


def test_an_extra_run_on_the_same_machine_is_left_out(root):
    others = _load("tp_followup_other_machines", FOLLOW / "other_machines.py")
    _gpus(write_run(root, plan_of(root), "H200", 1, default_truth()), "a")
    _other_run(root, default_truth(), machine="a")
    text, report = others.compare(root)
    assert len(text.splitlines()) == 1 and "it has GPUs of h200-run1" in report


def test_the_gate_on_an_extra_run_names_failed_checks_and_asks_for_no_repeat(root, capsys):
    gates = _load("tp_followup_l1_gates", FOLLOW / "l1_gates.py")
    _other_run(root, _failing(default_truth()))
    assert gates.main(["other-h200", "--data", str(root), "--stage", "other"]) == 1
    out = capsys.readouterr().out
    assert "recovery rule failed" in out and "is not repeated" in out


def test_other_machines_check_finds_a_stale_table(root):
    others = _load("tp_followup_other_machines", FOLLOW / "other_machines.py")
    assert others.main(["--data", str(root), "--check"]) == 1
    assert others.main(["--data", str(root)]) == 0
    assert others.main(["--data", str(root), "--check"]) == 0
