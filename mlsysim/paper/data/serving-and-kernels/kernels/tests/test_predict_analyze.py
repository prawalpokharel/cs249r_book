import csv
import json
import math
import sys
import warnings
from pathlib import Path

import pytest

KERNELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KERNELS))
warnings.filterwarnings("ignore")

import analyze_c  # noqa: E402
import grid  # noqa: E402
import predict_c  # noqa: E402

PLAN = grid.load_plan()


@pytest.fixture(scope="module")
def registry():
    return predict_c.Registry(PLAN)


def test_rate_source_mirrors_peak_for_precision(registry):
    for device in PLAN["devices"]:
        hw = registry.hw[device]
        for precision in PLAN["prediction"]["precision_map"]:
            key, fallback = registry.rate_key(device, precision)
            peak = registry.peak_flops(device, precision)
            if fallback:
                assert peak == hw.compute.peak_flops.m_as("flop/s")
            else:
                rates = {k.lower(): v for k, v in hw.compute.precision_flops.items()}
                assert peak == rates[key].m_as("flop/s")


def test_fallback_cells_are_the_ones_the_plan_lists(registry):
    cells = {(d, p) for d in PLAN["devices"] for p in ("fp32", "tf32", "fp16", "bf16", "fp8")
             if registry.rate_key(d, p)[1] and (p != "fp8" or PLAN["devices"][d]["fp8"])}
    assert cells == {("l4", "tf32"), ("l4", "fp16"), ("l4", "bf16"), ("l4", "fp8"), ("b300", "fp32"),
                     ("b300", "tf32"), ("h200", "fp16"), ("h200", "bf16")}


def test_knee_is_where_the_roofline_terms_meet(registry):
    n, k = grid.model_matrices(PLAN["models"]["llama3_70b"])["down"]
    rate = registry.peak_flops("h100", "bf16") * 0.5
    bw = registry.bandwidth("h100")
    m = predict_c.knee_m(n, k, 2, 2, 2, rate, bw)
    nbytes = m * k * 2 + k * n * 2 + m * n * 2
    t = registry.time(2 * m * n * k, nbytes, rate, bw)
    assert math.isclose(t["compute_s"], t["memory_s"], rel_tol=1e-9)
    for factor, bound in ((0.5, "memory"), (2.0, "compute")):
        mm = m * factor
        assert registry.time(2 * mm * n * k, mm * k * 2 + k * n * 2 + mm * n * 2, rate, bw)["bound"] == bound
    assert predict_c.knee_m(n, k, 2, 2, 2, 1e30, 1.0) == math.inf  # memory never catches up


def test_predictions_are_deterministic_and_bandwidth_points_memory_bound(registry, tmp_path):
    rows = predict_c.predictions(PLAN, registry)
    assert len(rows) == sum(len(grid.all_points(PLAN, d)) for d in PLAN["devices"])
    for r in rows:
        if r["kind"] == "bandwidth":
            assert r["bound"] == "memory" and math.isclose(r["time_s"], r["bytes"] / (r["bandwidth_gbs"] * 1e9))
    again = predict_c.predictions(PLAN, registry)
    assert [r["time_s"] for r in rows] == [r["time_s"] for r in again]


def test_fit_knee_recovers_exact_data():
    ms = PLAN["gemm_shapes"]["m_values"]
    a, b = 2e-4, 1e-6  # knee at 200
    fit = analyze_c.fit_knee(ms, [max(a, b * m) for m in ms])
    assert fit["rmse"] < 1e-12 and math.isclose(fit["knee_m"], 200.0, rel_tol=1e-9)
    flat = analyze_c.fit_knee(ms, [a] * len(ms))
    assert flat["knee_m"] >= max(ms)
    linear = analyze_c.fit_knee(ms, [b * m for m in ms])
    assert linear["knee_m"] <= min(ms)
    assert analyze_c.fit_knee([1, 2, 4], [1, 1, 1])["kind"] == "too few points"


# ----------------------------------------------------------------------------- synthetic runs
SCALES = {"inst-a": 1.0, "inst-b": 1.05, "inst-c": 0.97}
BW_FRAC, ETA, MM_BW, MM_ETA, ATTN = 0.9, 0.7, 0.85, 0.6, 1.5


def synthetic_time(registry, device, point, scale):
    bw = registry.bandwidth(device)
    if point["kind"] in ("bandwidth", "babelstream"):
        return point["bytes"] / (BW_FRAC * bw) * scale
    peak = registry.peak_flops(device, point["precision"])
    if point["unit"] == "gemm_square":
        return point["flops"] / (ETA * peak) * scale
    if point["kind"] == "gemm":
        a = point["n"] * point["k"] * grid.element_bytes(PLAN, point["precision"]) / (MM_BW * bw)
        return max(a, point["flops"] / (MM_ETA * peak)) * scale
    return registry.time(point["flops"], point["bytes"], peak * 0.5, bw)["time_s"] * ATTN * scale


def telemetry_block(n_points: int, reasons: float = 0.0) -> dict:
    """One sample per point at t = 0.5 + i seconds, inside point i's window [i, i + 1]."""
    from suite import telemetry
    from suite.timing import encode_floats

    values = {"t": [0.5 + i for i in range(n_points)], "sm_mhz": [1980.0] * n_points,
              "mem_mhz": [2619.0] * n_points, "temp_c": [55.0] * n_points, "power_w": [500.0] * n_points,
              "reasons": [reasons] * n_points, "util_pct": [100.0] * n_points}
    return {"fields": list(telemetry.SAMPLE_FIELDS), "rows": n_points, "t0": 0.0,
            "columns": {f: encode_floats(values[f]) for f in telemetry.SAMPLE_FIELDS}}


def make_runs(registry, base: Path, device="h100", flagged_first=False):
    for instance, scale in SCALES.items():
        run = base / instance
        for p in range(1, PLAN["passes"] + 1):
            (run / f"pass{p}").mkdir(parents=True)
            (run / f"pass{p}" / "00_env.json").write_text(json.dumps(
                {"unit": "env", "pass": p, "device_key": device, "ok": True, "gpu_hash_start": instance,
                 "gpu_hash_end": instance, "torch": {"version": "x"}, "nvml": {}, "gpu": {}, "packages": {}}))
            for i, unit in enumerate(grid.pass_order(PLAN, p), start=1):
                pts = []
                for j, point in enumerate(grid.points(PLAN, unit, device)):
                    t = synthetic_time(registry, device, point, scale)
                    window = {"t_start": j * 10**9, "t_end": (j + 1) * 10**9}
                    if point["kind"] == "babelstream":
                        pts.append({"id": point["id"], "mode": "babelstream", "avg_runtime": 1.1 * t,
                                    "min_runtime": t, **window})
                    else:
                        pts.append({"id": point["id"], "mode": "events", "median_s": t, "kernel_s": 0.98 * t,
                                    "timed_start_ns": window["t_start"] + 2 * 10**8, "timed_end_ns": window["t_end"],
                                    **window})
                (run / f"pass{p}" / f"{i:02d}_{unit.replace(':', '__')}.json").write_text(json.dumps(
                    {"unit": unit, "pass": p, "device_key": device, "points": pts, "gpu_hash_start": instance,
                     "gpu_hash_end": instance,
                     "telemetry": telemetry_block(len(pts), 64.0 if flagged_first and p == 1 else 0.0)}))
        (run / "launch.json").write_text(json.dumps({"device": device, "provider": "test", "status": "counted",
                                                     "gpu_hash": instance}))
    voided = base / "voided-run"
    voided.mkdir()
    (voided / "launch.json").write_text(json.dumps({"device": device, "status": "voided"}))


@pytest.fixture(scope="module")
def analysis(registry, tmp_path_factory):
    base = tmp_path_factory.mktemp("runs")
    make_runs(registry, base)
    obs, inst = analyze_c.load_observations(PLAN, base)
    return analyze_c.Analysis(PLAN, registry, obs, inst)


def test_only_counted_runs_are_read(analysis):
    assert sorted(i["instance"] for i in analysis.instances) == sorted(SCALES)


def test_sustained_bandwidth_and_eta(analysis, registry):
    s = analysis.sustained("h100")
    assert math.isclose(s["median"], BW_FRAC * registry.bandwidth("h100"), rel_tol=1e-9)
    assert s["n"] == 3 and s["min"] < s["median"] < s["max"]
    rows = {(r["variant"], r["precision"]): r for r in analysis.eta() if r["device"] == "h100"}
    assert math.isclose(rows[("all", "fp8")]["eta_median"], ETA, rel_tol=1e-9)
    assert rows[("all", "fp8")]["fallback"] is False


def test_v4_inputs_come_from_fit_set(analysis, registry):
    v4 = analysis.v4_inputs()
    assert set(v4) == {"h100"}
    assert math.isclose(v4["h100"]["efficiency"], ETA, rel_tol=1e-9)
    assert math.isclose(v4["h100"]["bandwidth_gbs"], BW_FRAC * registry.bandwidth("h100") / 1e9, rel_tol=1e-9)


def test_knees_and_labels(analysis, registry):
    knees = [r for r in analysis.knees() if r["variant"] == "all" and r["matrix"] == "down"
             and r["model"] == "llama3_70b" and r["precision"] == "bf16"]
    assert len(knees) == 1
    n, k = grid.model_matrices(PLAN["models"]["llama3_70b"])["down"]
    a = n * k * 2 / (MM_BW * registry.bandwidth("h100"))
    b = 2 * n * k / (MM_ETA * registry.peak_flops("h100", "bf16"))
    assert math.isclose(knees[0]["knee_m_median"], a / b, rel_tol=1e-6)
    held = analysis.held_out()
    labels = analysis.labels(analysis.knees(), held)
    assert labels and all(abs(r["octaves_from_knee"]) > 1 for r in labels)


def test_c1_uses_only_fit_set_inputs(analysis, registry):
    inputs = analysis.c1_inputs("h100")
    assert math.isclose(inputs["rates"]["bf16"], ETA * registry.peak_flops("h100", "bf16"), rel_tol=1e-9)
    held = [h for h in analysis.held_out() if h["variant"] == "all"]
    assert held and all(not h["point_id"].startswith(("sq/", "bw/", "bs/")) for h in held)
    q4 = analysis.q4(held)
    groups = {r["group"] for r in q4}
    assert groups == set(PLAN["analysis"]["q4_groups"])
    counted = sum(r["n"] for r in q4 if r["device"] == "all" and r["prediction"] == "registry"
                  and r["group"].startswith("gemm"))
    cold = sum(1 for h in held if h["kind"] == "gemm" and not h["warm"])
    assert counted == cold  # every cold model-shaped GEMM, M = 768 included, is in one group


def test_clean_variant_drops_flagged_pass_values():
    obs = [{"device": "h100", "instance": "i", "pass": p, "point_id": "x", "median_s": float(p), "flagged": p == 3}
           for p in (1, 2, 3)]
    assert analyze_c.instance_values(obs, "all")[("h100", "i", "x")] == 2.0
    assert analyze_c.instance_values(obs, "clean")[("h100", "i", "x")] == 1.5


def test_frozen_prediction_check_refuses_a_change(registry, tmp_path):
    rows = predict_c.predictions(PLAN, registry)
    predict_c.write_csv(tmp_path / "predictions_registry.csv", predict_c.FIELDS, rows)
    analyze_c.check_registry_predictions(PLAN, registry, tmp_path)
    text = (tmp_path / "predictions_registry.csv").read_text().splitlines()
    reader = list(csv.reader(text))
    col = reader[0].index("time_s")
    reader[5][col] = str(float(reader[5][col]) * 1.01)
    with open(tmp_path / "predictions_registry.csv", "w", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(reader)
    with pytest.raises(SystemExit):
        analyze_c.check_registry_predictions(PLAN, registry, tmp_path)


def test_sustained_table_and_label_summary(analysis, registry):
    rows = {r["variant"]: r for r in analysis.sustained_table() if r["device"] == "h100"}
    assert math.isclose(rows["all"]["read_over_registry"], BW_FRAC, rel_tol=1e-9)
    assert math.isclose(rows["all"]["read_over_ubenchx"], BW_FRAC * registry.bandwidth("h100") / 1e9 / 3053,
                        rel_tol=1e-9)
    labels = analysis.labels(analysis.knees(), analysis.held_out())
    summary = analysis.label_summary(labels)
    assert {r["device"] for r in summary} == {"h100", "all"}
    assert all(0 <= r["registry_agree_share"] <= 1 for r in summary)


def test_datasheet_column_has_a_source_for_every_device_and_maps_slow_accumulation(analysis):
    sheet = PLAN["prediction"]["datasheet_dense_tflops"]
    for device, spec in PLAN["devices"].items():
        assert sheet[device]["source"].startswith("https://www.nvidia.com/")
        assert ("fp8" in sheet[device]) == spec["fp8"]
    rows = {r["precision"]: r for r in analysis.eta() if r["variant"] == "all" and r["device"] == "h100"}
    assert rows["fp8_slowacc"]["datasheet_tflops"] == rows["fp8"]["datasheet_tflops"] == 1979


def test_clean_variant_matches_all_when_no_slowdown(analysis):
    a = analysis.sustained("h100", "all")
    c = analysis.sustained("h100", "clean")
    assert c["n"] == 3 and math.isclose(a["median"], c["median"])
    flags = analysis.flags()
    assert all(r["unknown_share"] == 0 and r["flagged_share"] == 0 for r in flags)
    assert all(r["kernel_time_missing_share"] == 0 for r in flags)


def test_flagged_pass_is_dropped_from_clean(registry, tmp_path):
    make_runs(registry, tmp_path, flagged_first=True)
    obs, inst = analyze_c.load_observations(PLAN, tmp_path)
    flagged = [o for o in obs if o.get("flagged") is True]
    assert flagged and all(o["pass"] == 1 for o in flagged)
    a = analyze_c.Analysis(PLAN, registry, obs, inst)
    assert a.sustained("h100", "clean")["n"] == 3  # passes 2 and 3 are left


def test_missing_telemetry_is_unknown_and_not_clean():
    window = analyze_c.point_telemetry([], 0, 10**9, 0xE8)
    assert window["flagged"] is None
    nan_reasons = [{"t": 0.5, "reasons": math.nan, "sm_mhz": 1.0, "temp_c": 1.0}]
    assert analyze_c.point_telemetry(nan_reasons, 0, 10**9, 0xE8)["flagged"] is None
    hot = nan_reasons + [{"t": 0.6, "reasons": 64.0, "sm_mhz": 1.0, "temp_c": 1.0}]
    assert analyze_c.point_telemetry(hot, 0, 10**9, 0xE8)["flagged"] is True
    obs = [{"device": "h100", "instance": "i", "pass": 1, "point_id": "x", "median_s": 1.0, "flagged": None}]
    assert analyze_c.instance_values(obs, "clean") == {}
    assert analyze_c.instance_values(obs, "all") == {("h100", "i", "x"): 1.0}


def test_babelstream_uses_the_fastest_iteration(analysis, registry):
    rows = [r for r in analysis.bandwidth() if r["variant"] == "all" and r["kind"] == "babelstream"]
    assert rows and all(math.isclose(r["over_registry"], BW_FRAC, rel_tol=1e-9) for r in rows)


def test_per_instance_and_timing_check(analysis):
    rows = analysis.per_instance()
    quantities = {r["quantity"] for r in rows}
    assert quantities == {"bandwidth_gbs", "square_gemm_tflops", "eta", "knee_m"}
    eta = [r for r in rows if r["quantity"] == "eta" and r["detail"] == "fp8" and r["variant"] == "all"]
    assert sorted(r["instance"] for r in eta) == sorted(SCALES)
    check = analysis.timing_check()
    assert check and all(math.isclose(r["median_over_kernel"], 1 / 0.98) for r in check)


def test_flat_and_linear_knees_give_bounded_labels(analysis):
    knee_rows = [{"variant": "all", "device": "h100", "model": "llama3_70b", "matrix": "down", "precision": "bf16",
                  "knee_m_median": math.inf}]
    held = [h for h in analysis.held_out() if h["variant"] == "all" and h["kind"] == "gemm" and not h["warm"]
            and "/llama3_70b/down/bf16/" in h["point_id"]]
    labels = analysis.labels(knee_rows, held)
    assert labels and all(r["measured_regime"] == "memory" and r["knee_is_bound"] for r in labels)
    assert max(int(r["point_id"].split("/M")[1].split("/")[0]) for r in labels) < 4096
    knee_rows[0]["knee_m_median"] = -math.inf
    labels = analysis.labels(knee_rows, held)
    assert labels and all(r["measured_regime"] == "compute" for r in labels)
    assert min(int(r["point_id"].split("/M")[1].split("/")[0]) for r in labels) > 2
