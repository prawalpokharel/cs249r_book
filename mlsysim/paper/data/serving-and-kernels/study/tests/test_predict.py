"""Checks that predict.py computes what plan.json says. No serving measurement is read."""

import csv
import json
import pathlib
import random
import subprocess
import sys

import pytest

STUDY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))

import predict  # noqa: E402

PLAN = json.loads((STUDY / "plan.json").read_text())


@pytest.fixture(scope="module")
def predictor():
    return predict.Predictor(PLAN)


def test_mean_length_matches_the_client_draw():
    assert predict.mean_length(1024) == 921.5
    assert predict.mean_length(8192) == 7372.5
    assert predict.mean_length(1000) == 900.0


def test_the_plan_lists_429_configurations_and_96_at_tp1():
    configs = predict.configs(PLAN)
    assert len(configs) == 429
    assert len({c["config_id"] for c in configs}) == 429
    assert sum(c["tp"] == 1 for c in configs) == 96


def test_tp1_step_equals_servingmodel_itl(predictor):
    from mlsysim.solvers import ServingModel

    config = {"device": "h200", "engine": "vllm", "tp": 1, "isl": 1000, "osl": 1000, "conc": 16}
    ours = predictor.predict(config, efficiency=0.5, layer_ms=0.0, tput=False)
    # n_in = n_out = 900, so the decode context is 1350 tokens.
    ref = ServingModel().solve(predictor.model, predictor.hardware["h200"], seq_len=1350, batch_size=16,
                               precision="fp8", efficiency=0.5)
    assert ours["tpot_ms"] == pytest.approx(ref.itl.m_as("ms"), rel=1e-9)


def test_tp1_prefill_equals_servingmodel_ttft(predictor):
    from mlsysim.solvers import ServingModel

    config = {"device": "b200", "engine": "trt", "tp": 1, "isl": 1000, "osl": 1000, "conc": 4}
    ours = predictor.predict(config, efficiency=0.5, layer_ms=0.0, tput=False)
    ref = ServingModel().solve(predictor.model, predictor.hardware["b200"], seq_len=900, batch_size=1,
                               precision="fp8", efficiency=0.5)
    assert ours["ttft_ms"] == pytest.approx(ref.ttft.m_as("ms"), rel=1e-9)


def test_tp_splits_the_terms_and_keeps_the_layer_time(predictor):
    base = {"device": "mi300x", "engine": "vllm", "isl": 1024, "osl": 8192, "conc": 32}
    one = predictor.predict({**base, "tp": 1}, efficiency=0.5, layer_ms=0.052, tput=False)
    four = predictor.predict({**base, "tp": 4}, efficiency=0.5, layer_ms=0.052, tput=False)
    assert four["decode_memory_ms"] == pytest.approx(one["decode_memory_ms"] / 4)
    assert four["decode_compute_ms"] == pytest.approx(one["decode_compute_ms"] / 4)
    layers = 80 * 0.052
    assert four["tpot_ms"] - layers == pytest.approx(max(four["decode_compute_ms"], four["decode_memory_ms"]))
    dispatch = predictor.hardware["mi300x"].dispatch_tax.m_as("ms")
    assert four["ttft_ms"] - dispatch == pytest.approx((one["ttft_ms"] - dispatch) / 4)


def test_bandwidth_override_scales_only_the_memory_term(predictor):
    config = {"device": "h100", "engine": "vllm", "tp": 2, "isl": 1024, "osl": 1024, "conc": 8}
    registry = predictor.predict(config, efficiency=0.5, layer_ms=0.0, tput=False)
    half = predictor.predict(config, efficiency=0.5, layer_ms=0.0, bandwidth_gbs=1675.0, tput=False)
    assert half["decode_memory_ms"] == pytest.approx(2 * registry["decode_memory_ms"])
    assert half["decode_compute_ms"] == pytest.approx(registry["decode_compute_ms"])
    assert predictor.hardware["h100"].memory.bandwidth.m_as("GB/s") == pytest.approx(3350.0)


def test_closed_loop_with_one_slot_is_the_sum_of_durations():
    ttft, tpot = 100.0, 10.0
    got = predict.closed_loop_tput(ttft, tpot, 1024, 1024, 1, 2, draws=3)
    expected = 0.0
    for seed in range(3):
        rng = random.Random(seed)
        ins = [rng.randint(819, 1024) for _ in range(10)]
        outs = [rng.randint(819, 1024) for _ in range(10)]
        duration = sum(ttft + (o - 1) * tpot for o in outs) / 1000.0
        expected += (sum(ins) + sum(outs)) / duration / 2
    assert got == pytest.approx(expected / 3)


def test_closed_loop_is_a_little_below_the_average_rate():
    ttft, tpot, conc, tp = 300.0, 20.0, 64, 2
    n_in, n_out = predict.mean_length(1024), predict.mean_length(1024)
    identity = conc * (n_in + n_out) / ((ttft + (n_out - 1) * tpot) / 1000.0) / tp
    got = predict.closed_loop_tput(ttft, tpot, 1024, 1024, conc, tp)
    assert 0.90 * identity < got < identity


def test_memory_limited_flag(predictor):
    small = {"device": "h200", "engine": "vllm", "tp": 1, "isl": 1024, "osl": 1024, "conc": 4}
    large = {"device": "h200", "engine": "vllm", "tp": 1, "isl": 8192, "osl": 1024, "conc": 64}
    assert not predictor.memory_limited(small)
    assert predictor.memory_limited(large)
    assert not predictor.memory_limited({**large, "tp": 8})


def test_ubench_bandwidth_takes_the_largest_transfer(tmp_path):
    rows = [{"bytes": 1024, "bandwidthGbps": 9999.0}, {"bytes": 2 ** 34, "bandwidthGbps": 3053.14},
            {"bytes": 2 ** 32, "bandwidthGbps": 3100.0}]
    (tmp_path / "x.json").write_text(json.dumps({"gpus": [{"rows": rows}]}))
    assert predict.ubench_bandwidth_gbs(tmp_path, "x.json") == 3053.14


def test_the_script_writes_every_blind_prediction(tmp_path):
    snapshot = STUDY.parent / "snapshots" / "s1-20261219"
    if not snapshot.exists():
        pytest.skip("snapshot not present")
    out = tmp_path / "predictions.csv"
    subprocess.run([sys.executable, str(STUDY / "predict.py"), str(STUDY / "plan.json"), str(snapshot), str(out)],
                   check=True, capture_output=True)
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 429 * 4
    assert {r["variant"] for r in rows} == {"V0", "V1", "V1h", "V2"}
    v2 = {r["device"]: float(r["bandwidth_gbs"]) for r in rows if r["variant"] == "V2"}
    assert v2 == pytest.approx({"h100": 3053.14, "h200": 4305.39, "b200": 6604.83, "mi300x": 3551.41,
                                "mi325x": 4109.5})
