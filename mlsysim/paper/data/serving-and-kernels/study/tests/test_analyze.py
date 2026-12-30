"""Checks analyze.py on synthetic measurements built from known settings. No real metric is read."""

import csv
import json
import pathlib
import shutil
import sys

import pytest

STUDY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))

import analyze  # noqa: E402
import predict  # noqa: E402

PLAN = json.loads((STUDY / "plan.json").read_text())
REAL = STUDY.parent / "snapshots" / "s1-20261219"
TRUE_ETA = 0.3


def history_row(config, run, date, started, ttft_ms, tpot_ms, tput):
    return {"model": "llama70b", "hardware": config["device"], "framework": config["engine"], "precision": "fp8",
            "isl": config["isl"], "osl": config["osl"], "conc": config["conc"],
            "decode_tp": config["tp"], "prefill_tp": config["tp"], "spec_method": "none", "disagg": False,
            "is_multinode": False, "date": date, "curve_date": date, "curve_run_started_at": started,
            "run_url": f"https://example/runs/{run}",
            "metrics": {"median_ttft": ttft_ms / 1000, "median_tpot": tpot_ms / 1000, "tput_per_gpu": tput,
                        "median_itl": 99.0}}


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """A snapshot whose TTFT is V2 at efficiency 0.3, TPOT is twice V2, throughput is V2 / 1.5."""
    if not REAL.exists():
        pytest.skip("snapshot not present")
    snap = tmp_path_factory.mktemp("snap")
    for dev in PLAN["devices"].values():
        shutil.copy(REAL / dev["ubenchx_file"], snap / dev["ubenchx_file"])
    predictor = predict.Predictor(PLAN)
    histories = {tuple(s): [] for s in PLAN["sequences"]}
    truth = {}
    for c in predict.configs(PLAN):
        _, layer_ms, bw = predict.variant_inputs(PLAN, snap, "V2", c["device"])
        v2 = predictor.predict(c, 0.5, layer_ms, bw)
        slow = predictor.predict(c, TRUE_ETA, layer_ms, bw, tput=False)
        truth[c["config_id"]] = (slow["ttft_ms"], 2 * v2["tpot_ms"], v2["tput_per_gpu"] / 1.5)
        ttft, tpot, tput = truth[c["config_id"]]
        rows = histories[(c["isl"], c["osl"])]
        for run, date, start, f in ((1, "2025-10-04", "2025-10-04 03:10:00+00", 0.98),
                                    (2, "2025-10-05", "2025-10-05 03:10:00+00", 1.0),
                                    (3, "2025-10-07", "2025-10-09 00:41:00+00", 1.02)):
            rows.append(history_row(c, run, date, start, ttft * f, tpot * f, tput * f))
        # Outside the window: created on 2025-10-03, an attempt started on 2025-10-10, and a later run.
        for run, date, start in ((7, "2025-10-03", "2025-10-03 05:00:00+00"),
                                 (8, "2025-10-09", "2025-10-10 01:00:00+00"),
                                 (9, "2025-10-10", "2025-10-10 03:00:00+00")):
            rows.append(history_row(c, run, date, start, ttft * 9, tpot * 9, tput * 9))
    for (isl, osl), rows in histories.items():
        (snap / f"history_{isl}_{osl}.json").write_text(json.dumps(rows))
    preds = tmp_path_factory.mktemp("pred") / "predictions.csv"
    predict.main(["predict.py", str(STUDY / "plan.json"), str(snap), str(preds)])
    predictions = list(csv.DictReader(preds.open()))
    targets = analyze.load_targets(PLAN, snap)
    out = analyze.run(PLAN, snap, predictions, targets, predictor)
    return snap, targets, out, truth, predictions, predictor


def test_window_keeps_only_runs_inside_it(synthetic):
    _, targets, _, truth, _, _ = synthetic
    assert len(targets) == 429
    for cid, values in targets.items():
        assert len(values["ttft_ms"]) == 3
        assert max(values["ttft_ms"]) < 1.05 * truth[cid][0]


def test_targets_are_medians_and_spreads(synthetic):
    _, _, (target_rows, _, _), truth, _, _ = synthetic
    for row in target_rows:
        assert row["ttft_ms"] == pytest.approx(truth[row["config_id"]][0])
        assert row["tpot_ms_spread"] == pytest.approx(0.04)


def test_calibration_recovers_the_true_efficiency(synthetic):
    _, _, (_, calibration_rows, _), _, _, _ = synthetic
    assert len(calibration_rows) == 7
    for row in calibration_rows:
        assert row["flag"] == ""
        assert row["efficiency"] == pytest.approx(TRUE_ETA, abs=1e-5)


def test_ratios_and_flags(synthetic):
    _, _, (_, _, results), _, _, _ = synthetic
    v2 = [r for r in results if r["variant"] == "V2"]
    v3 = [r for r in results if r["variant"] == "V3"]
    assert len(v2) == len(v3) == 429
    assert all(r["tpot_ms_ratio"] == pytest.approx(0.5) for r in v2)
    assert all(r["tput_per_gpu_ratio"] == pytest.approx(1.5) for r in v2)
    assert all(r["ttft_ms_ratio"] == pytest.approx(1.0, abs=1e-4) for r in v3)
    assert sum(r["calibration"] for r in v2) == sum(r["calibration"] for r in v3) == 7
    assert sum(r["trt_batch_wait"] for r in v2) == 36
    assert sum(r["trt_batch_wait"] for r in v2 if r["set"] == "primary") == 12
    assert {r["set"] for r in v3 if r["tp"] == 1} == {"primary"}


def test_interference_term(synthetic):
    _, _, (_, _, results), _, _, _ = synthetic
    v3 = {r["config_id"]: r for r in results if r["variant"] == "V3"}
    s1 = {r["config_id"]: r for r in results if r["variant"] == "S1"}
    for cid, r in s1.items():
        n_out = predict.mean_length(r["osl"])
        added = (r["conc"] - 1) * (v3[cid]["ttft_ms_pred"] - v3[cid]["tpot_ms_pred"]) / (n_out - 1)
        assert r["tpot_ms_pred"] == pytest.approx(v3[cid]["tpot_ms_pred"] + added)


def test_pooling_drops_calibration_and_flagged_rows(synthetic):
    _, _, (_, _, results), _, _, _ = synthetic
    summary = analyze.summarize(results)
    pick = {(s["variant"], s["set"], s["metric"], s["grouping"], s["group"]): s for s in summary}
    primary_v0 = [r for r in results if r["variant"] == "V0" and r["set"] == "primary"]
    keep = [r for r in primary_v0 if not r["calibration"] and not r["memory_limited"]]
    keep_ttft = [r for r in keep if not r["trt_batch_wait"]]
    assert pick[("V0", "primary", "tpot_ms", "all", "all")]["n"] == len(keep)
    assert pick[("V3", "primary", "tpot_ms", "all", "all")]["n"] == len(keep)
    assert pick[("V0", "primary", "ttft_ms", "all", "all")]["n"] == len(keep_ttft)
    assert pick[("V2", "primary", "tpot_ms", "all", "all")]["gmean_ratio"] == pytest.approx(0.5)
    assert ("V0", "primary", "ttft_ms", "excluded", "trt_batch_wait") in pick
    assert not any(k[3] == "both" or k[1] == "both" for k in pick)


def test_headline_statistics(synthetic):
    _, _, (_, _, results), _, _, _ = synthetic
    rows = analyze.headline(results)
    get = {(r["id"], r["variant"], r["metric"], r["statistic"]): r for r in rows}
    assert get[("H1", "V0", "tpot_ms", "gmean_ratio")]["value"] < 0.5  # V0 is faster than V2, truth is 2 x V2
    assert get[("H3", "V3", "ttft_ms", "gmean_ratio")]["value"] == pytest.approx(1.0, abs=1e-4)
    # V2 lowers bandwidth, so TPOT moves toward a truth set above every variant.
    assert get[("H2", "V2 vs V1", "tpot_ms", "share_improved")]["value"] == 1.0
    assert get[("H2", "V1 vs V0", "tpot_ms", "share_improved")]["value"] == 1.0
    assert ("sens-no-mi325x", "V3", "tpot_ms", "gmean_ratio") in get
    assert ("sens-layer-0.086", "V1h vs V0", "tput_per_gpu", "share_improved") in get


def test_a_changed_predictions_file_is_refused(synthetic):
    snap, targets, _, _, predictions, predictor = synthetic
    altered = [dict(r) for r in predictions]
    altered[5]["tpot_ms"] = str(float(altered[5]["tpot_ms"]) * 1.01)
    with pytest.raises(ValueError, match="differs from a fresh run"):
        analyze.run(PLAN, snap, altered, targets, predictor)


def test_two_rows_from_one_run_are_refused(tmp_path):
    config = predict.configs(PLAN)[0]
    rows = [history_row(config, 1, "2025-10-05", "2025-10-05 03:00:00+00", 1, 1, 1)] * 2
    for isl, osl in PLAN["sequences"]:
        same = (isl, osl) == (config["isl"], config["osl"])
        (tmp_path / f"history_{isl}_{osl}.json").write_text(json.dumps(rows if same else []))
    with pytest.raises(ValueError, match="two rows"):
        analyze.load_targets(PLAN, tmp_path)


def test_a_configuration_without_runs_is_refused(synthetic):
    snap, targets, _, _, predictions, predictor = synthetic
    partial = dict(list(targets.items())[1:])
    with pytest.raises(ValueError, match="no run in the window"):
        analyze.run(PLAN, snap, predictions, partial, predictor)
