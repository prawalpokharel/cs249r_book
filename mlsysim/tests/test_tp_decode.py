"""Tests for the tensor-parallel decode test in paper/data/gpu-tp-decode/.

The GPU runner cannot run here; these check the plan, the launcher, the predictions,
the profile parser, and the analysis on synthetic runs with known answers.
"""

from __future__ import annotations

import ast
import copy
import csv
import gzip
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

PAPER = Path(__file__).resolve().parents[1] / "paper"
SCRIPTS = PAPER / "scripts"
DATA = PAPER / "data" / "gpu-tp-decode"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(SCRIPTS))
    spec.loader.exec_module(module)
    return module


measure = _load("measure_tp_decode")
predict = _load("predict_tp_decode")
analysis = _load("analyze_tp_decode")
tp_profile = _load("tp_profile")
PLAN = json.loads((DATA / "plan.json").read_text())


# --------------------------------------------------------------------------- plan and launcher


def test_plans_are_valid():
    for name in ("plan.json", "pilot-plan.json"):
        assert measure.plan_problems(json.loads((DATA / name).read_text())) == []


def test_plan_matches_the_declared_design():
    configs = PLAN["configs"]
    assert len(configs) == 134
    assert sum(c["arm"] == "default" for c in configs) == 97
    assert sum(c["arm"] == "nccl" for c in configs) == 34
    assert {c["batch"] for c in configs if c["arm"] == "default"} == {1, 16, 64}
    for device in PLAN["devices"]:
        for workload in PLAN["workloads"]:
            degrees = sorted({c["tp"] for c in configs if c["device"] == device and c["workload"] == workload
                              and c["arm"] == "default"})
            parallel = [k for k in degrees if k > 1]
            nccl = sorted({c["tp"] for c in configs if c["device"] == device and c["workload"] == workload
                           and c["arm"] == "nccl"})
            assert nccl == sorted({parallel[0], parallel[-1]})
    assert all(c["batch"] in (1, 64) for c in configs if c["arm"] == "nccl")
    assert all(c["workload"] == "llama31_70b" and c["tp"] == 8 and c["batch"] == 1
               for c in configs if c["arm"] == "eager")
    big = {(c["device"], c["tp"]) for c in configs if c["workload"] == "llama31_70b"}
    assert big == {(d, k) for d in ("H100", "H200", "A100") for k in (2, 4, 8)}
    # 70B at TP = 2 on 80 GB boards runs only batches 1 and 16, at the declared 0.95 memory utilization.
    for device in ("H100", "A100"):
        assert {c["batch"] for c in configs if c["device"] == device and c["workload"] == "llama31_70b"
                and c["tp"] == 2 and c["arm"] == "default"} == {1, 16}
    assert {w["efficiency"] for w in PLAN["workloads"].values()} == {0.5}
    assert PLAN["trials"] == 5 and PLAN["repeats_overrides"] == {"H100:llama31_70b": 4}
    assert PLAN["primary_cell"]["device"] == "H100" and PLAN["primary_cell"]["batch"] == 1


@pytest.mark.parametrize("mutate, message", [
    (lambda p: p["workloads"]["llama31_8b"]["vllm"].update(enable_prefix_caching=True), "enable_prefix_caching"),
    (lambda p: p["configs"][0].update(batch=65), "max_num_seqs"),
    (lambda p: p["configs"][0].update(tp=3), "tp must be"),
    (lambda p: p["devices"]["H100"].update(modal_gpu="H100!"), "modal_gpu must request 8"),
    (lambda p: p["workloads"]["llama31_8b"].update(hf_revision="main"), "hf_revision"),
    (lambda p: p["configs"].append(dict(p["configs"][0])), "duplicated"),
])
def test_plan_rejects_undeclared_or_ambiguous_settings(mutate, message):
    plan = copy.deepcopy(PLAN)
    mutate(plan)
    assert any(message in p for p in measure.plan_problems(plan))


def test_launcher_requests_the_gpus_the_plan_names():
    tree = ast.parse((SCRIPTS / "modal_tp_decode.py").read_text())
    requested = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("measure_"):
            for decorator in node.decorator_list:
                for keyword in getattr(decorator, "keywords", []):
                    if keyword.arg == "gpu":
                        requested[node.name.removeprefix("measure_").upper()] = keyword.value.value
    assert requested == {key: device["modal_gpu"] for key, device in PLAN["devices"].items()}


def test_launcher_alternates_order_and_placement_and_gives_the_primary_cell_four_containers():
    launcher = _load_launcher()
    jobs = launcher.plan_jobs(PLAN, list(PLAN["devices"]), list(PLAN["workloads"]), 0, "", "T")
    assert len(jobs) == 20
    schedule = {}
    for device, workload, order, placement, name in jobs:
        schedule.setdefault((device, workload), []).append((order, placement))
        assert name.startswith(device.lower())
    assert schedule[("H100", "llama31_70b")] == [("up", "low"), ("down", "high"), ("down", "low"), ("up", "high")]
    assert schedule[("A100", "llama2_13b")] == [("up", "low"), ("down", "high")]


def _load_launcher():
    pytest.importorskip("modal")
    return _load("modal_tp_decode")


def test_engines_run_tp_degrees_and_batches_up_or_down():
    configs = [c for c in PLAN["configs"] if c["device"] == "H100" and c["workload"] == "llama31_8b"]
    up = measure.engine_groups(PLAN, configs, "up")
    down = measure.engine_groups(PLAN, configs, "down")
    assert [(tp, arm) for tp, arm, _ in up] == [(1, "default"), (2, "default"), (2, "nccl"), (4, "default"),
                                               (8, "default"), (8, "nccl")]
    assert [(tp, arm) for tp, arm, _ in down] == [(8, "nccl"), (8, "default"), (4, "default"), (2, "nccl"),
                                                 (2, "default"), (1, "default")]
    assert [c["batch"] for c in up[0][2]] == [1, 16, 64]
    assert [c["batch"] for c in down[-1][2]] == [64, 16, 1]


def test_one_gpu_engines_run_in_process_and_arms_add_their_settings():
    workload = PLAN["workloads"]["llama31_8b"]
    assert "distributed_executor_backend" not in measure.engine_settings(PLAN, workload, 1, "default", "H100")
    assert measure.engine_settings(PLAN, workload, 8, "default", "H100")["distributed_executor_backend"] == "mp"
    assert measure.engine_settings(PLAN, workload, 8, "nccl", "H100")["disable_custom_all_reduce"] is True
    assert measure.engine_settings(PLAN, workload, 8, "eager", "H100")["enforce_eager"] is True
    big = PLAN["workloads"]["llama31_70b"]
    assert measure.engine_settings(PLAN, big, 2, "default", "H100")["gpu_memory_utilization"] == 0.95
    assert measure.engine_settings(PLAN, big, 2, "default", "H200")["gpu_memory_utilization"] == 0.85
    assert measure.engine_settings(PLAN, big, 4, "default", "H100")["gpu_memory_utilization"] == 0.85


def test_high_placement_uses_the_other_end_of_the_node():
    assert measure.placement_indices("low", 2, 8) == [0, 1]
    assert measure.placement_indices("high", 2, 8) == [6, 7]
    assert measure.placement_indices("high", 8, 8) == list(range(8))


# --------------------------------------------------------------------------- predictions


def test_committed_predictions_cover_every_configuration():
    rows = list(csv.DictReader(io.StringIO((DATA / "predictions.csv").read_text())))
    assert [r["id"] for r in rows] == [c["id"] for c in PLAN["configs"]]
    provenance = json.loads((DATA / "predictions.provenance.json").read_text())
    assert set(provenance["proportional_rule"]) == {"idle_fraction", "dynamic_fraction"}


def test_p1_at_one_gpu_is_serving_models_itl_and_p0_is_the_floor():
    from mlsysim import Hardware, Models
    from mlsysim.solvers import DecodeBoundModel, ServingModel

    for cid in ("h100-llama31-8b-tp1-default-b1", "a100-llama2-13b-tp1-default-b64"):
        config = next(c for c in PLAN["configs"] if c["id"] == cid)
        row = predict.predict(PLAN, config)
        model = {"llama31_8b": Models.Language.Llama3_8B, "llama2_13b": Models.Language.Llama2_13B}[config["workload"]]
        hardware = {"H100": Hardware.Cloud.H100, "A100": Hardware.Cloud.A100}[config["device"]]
        itl = ServingModel().solve(model, hardware, seq_len=384, batch_size=config["batch"], precision="fp16",
                                   efficiency=0.5).itl.m_as("ms")
        assert row["p1_serving_ms"] == pytest.approx(itl, rel=1e-9)
        floor = DecodeBoundModel().solve(model, hardware, "fp16", config["batch"]).memory_time.m_as("ms")
        assert row["p0_floor_ms"] == pytest.approx(floor, rel=1e-9)
        assert row["collectives_ms"] == 0


def test_p2_adds_two_ring_allreduces_per_layer():
    from mlsysim import Hardware
    from mlsysim.physics.communication import calc_ring_allreduce_time

    config = next(c for c in PLAN["configs"] if c["id"] == "h100-llama31-70b-tp8-default-b1")
    row = predict.predict(PLAN, config)
    nvlink = Hardware.Cloud.H100.nvlink
    from mlsysim import Systems
    assert Systems.Nodes.DGX_H100.intra_node_bw == nvlink.bandwidth_per_direction  # DistributedModel's TP rate
    per_op = calc_ring_allreduce_time(8192 * 2, 8, nvlink.bandwidth_per_direction, nvlink.latency).m_as("ms")
    assert row["allreduces_per_step"] == 160
    assert row["p2_composed_ms"] == pytest.approx(row["p1_serving_ms"] + 160 * per_op, rel=1e-9)
    assert row["p0_floor_ms"] == pytest.approx(141.2e9 / 8 / 3.35e12 * 1000, rel=1e-6)
    eager = predict.predict(PLAN, next(c for c in PLAN["configs"] if c["id"] == "h100-llama31-70b-tp8-eager-b1"))
    assert eager["layer_tax_ms"] == pytest.approx(80 * 0.015)
    assert eager["p2_composed_ms"] == pytest.approx(row["p2_composed_ms"] + 80 * 0.015)
    # The adjusted floor drops the embedding table and adds the KV cache.
    kv = row["kv_bytes"]
    assert row["p0_adjusted_ms"] == pytest.approx((141.2e9 - 128256 * 8192 * 2 + kv) / 8 / 3.35e12 * 1000, rel=1e-6)


# --------------------------------------------------------------------------- profile parser


def _trace(path: Path, steps: int, gemm_us=50.0, attn_us=20.0, ar_us=10.0):
    events, t, corr = [], 1000.0, 1
    for _ in range(steps):
        events.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaGraphLaunch", "ts": t - 5, "dur": 4,
                       "args": {"correlation": corr}})
        for name, dur in (("sm90_xmma_gemm_f16f16", gemm_us), ("flash_fwd_splitkv_kernel", attn_us),
                          ("cross_device_reduce_1stage", ar_us), ("rms_norm_kernel", 5.0)):
            events.append({"ph": "X", "cat": "kernel", "name": name, "ts": t, "dur": dur,
                           "args": {"correlation": corr}})
            t += dur + 1.0  # 1 us idle after every kernel
        events.append({"ph": "X", "cat": "kernel", "name": "argmax_sampling", "ts": t + 10, "dur": 8,
                       "args": {"correlation": 10_000 + corr}})
        t += 100.0
        corr += 1
    with gzip.open(path, "wt") as handle:
        json.dump({"traceEvents": events}, handle)


def test_profile_counts_each_graph_launch_as_a_decode_step(tmp_path):
    path = tmp_path / "host_123.1.pt.trace.json.gz"
    _trace(path, steps=5)
    summary = tp_profile.summarize(path, decode_steps=5)
    assert summary["graph_launches"] == 5 and summary["graph_steps_with_kernels"] == 5
    m = summary["median_us"]
    assert m["graph_gemm"] == 50 and m["graph_attention"] == 20 and m["graph_collective"] == 10
    assert m["graph_other"] == 5
    assert m["idle_in_graph"] == pytest.approx(3.0)  # three 1 us gaps between four kernels
    assert m["between_other"] == 8
    assert m["period"] == pytest.approx(85 + 4 + 100)


@pytest.mark.parametrize("name, expected", [
    ("cross_device_reduce_1stage<half, 8>", "collective"), ("ncclDevKernel_AllReduce_Sum_f16_RING_LL", "collective"),
    ("flash_fwd_splitkv_kernel", "attention"), ("reshape_and_cache_flash_kernel", "attention"),
    ("sm90_xmma_gemm_f16f16_f16f32", "gemm"), ("nvjet_hsh_128x256_64x4_2x1_v_bz_coopA_TNT", "gemm"),
    ("gemv2T_kernel_val", "gemm"), ("rms_norm_kernel", "other"), ("act_and_mul_kernel", "other"),
])
def test_kernel_categories(name, expected):
    assert tp_profile.category(name) == expected


# --------------------------------------------------------------------------- analysis on synthetic runs


def _small_plan(tmp_path: Path) -> tuple[Path, dict]:
    """The real plan restricted to H100, with predictions written for it."""
    root = tmp_path / "gpu-tp-decode"
    root.mkdir()
    plan = copy.deepcopy(PLAN)
    plan["configs"] = [c for c in plan["configs"] if c["device"] == "H100" and c["arm"] != "eager"
                       and c["workload"] in ("llama31_8b", "llama31_70b")]
    plan["devices"] = {"H100": plan["devices"]["H100"]}
    (root / "plan.json").write_text(json.dumps(plan))
    assert predict.main(["--data", str(root)]) == 0
    return root, plan


def _phase(t0, seconds, k, watts, units=None, extra=None):
    entry = {"t0": t0, "t1": t0 + seconds, "energy_mj_start": [1000] * k,
             "energy_mj_end": [1000 + int(watts * seconds * 1000)] * k,
             "state_start": [{"clock_event_reasons": 0}] * k, "state_end": [{"clock_event_reasons": 0}] * k}
    if units is not None:
        entry["units"] = units
    entry.update(extra or {})
    return entry


def _write_run(root: Path, plan: dict, name: str, workload: str, itl_ms, *, noise=0.0, gpu_name=None,
               custom=True, collectives=None) -> Path:
    run = root / "runs" / name
    run.mkdir(parents=True)
    gpus = [{"name": gpu_name or plan["devices"]["H100"]["expected_name"], "uuid": f"GPU-{name}-{i}"}
            for i in range(8)]
    total = plan["warmup_trials"] + plan["trials"]
    engines = {}
    for config in (c for c in plan["configs"] if c["workload"] == workload):
        k = config["tp"]
        engines[(k, config["arm"])] = {"tp": k, "arm": config["arm"], "custom_allreduce": custom and k > 1}
        for trial in range(total):
            step = itl_ms(config) * (1 + noise * ((trial % 3) - 1)) / 1000.0
            prefill, generate = 0.5, 2 * (0.5 + 511 * step)
            record = {"schema": measure.RECORD_SCHEMA, "config_id": config["id"], "trial": trial,
                      "warmup": trial < plan["warmup_trials"], "tp": k, "arm": config["arm"],
                      "batch": config["batch"], "gpu_uuids": [g["uuid"] for g in gpus[:k]],
                      "custom_allreduce": custom and k > 1, "status": "ok", "error": None, "preemptions": 0,
                      "phases": {"idle": _phase(0, 5, k, 100), "prefill": _phase(5, 10 * prefill, k, 300, 10),
                                 "generate": _phase(10, generate, k, 400, 2, {"request_itl_ms": step * 1000})}}
            measure.protocol.append_trial(run, record)
    header = {"device_key": "H100", "workload": workload, "gpus": gpus,
              "plan_sha256": measure.protocol.sha256_file(root / "plan.json"), "engines": list(engines.values()),
              "collectives": collectives or {}}
    measure.write_manifest(run, header)
    return run


def _floor(root, config):
    rows = {r["id"]: r for r in csv.DictReader(io.StringIO((root / "predictions.csv").read_text()))}
    return float(rows[config["id"]]["p0_floor_ms"])


def test_decode_step_is_the_generation_minus_its_prefill(tmp_path):
    root, plan = _small_plan(tmp_path)
    _write_run(root, plan, "h100-a", "llama31_8b", lambda c: 7.0)
    outputs, _ = analysis.analyze(root)
    rows = list(csv.DictReader(io.StringIO(outputs["summary.csv"])))
    row = next(r for r in rows if r["id"] == "h100-llama31-8b-tp1-default-b1")
    assert float(row["itl_ms"]) == pytest.approx(7.0, rel=1e-6)
    # Two generations at 400 W minus two one-token generations' share of the 300 W prefill phase.
    generate = 2 * (0.5 + 511 * 0.007)
    expected = (400 * generate - 300 * 5.0 / 10 * 2) / (generate - 5.0 / 10 * 2)
    assert float(row["power_w_per_gpu"]) == pytest.approx(expected, rel=1e-6)
    assert float(row["energy_j_per_token"]) == pytest.approx(expected * 0.007, rel=1e-6)


@pytest.mark.parametrize("model, verdict", [
    (lambda floor: 0.9 + floor / 0.8, "fixed per-step cost"),
    (lambda floor: floor / 0.8, "constant fraction"),
])
def test_q1_verdict_follows_the_declared_rule(tmp_path, model, verdict):
    root, plan = _small_plan(tmp_path)
    for name in ("h100-a", "h100-b"):
        _write_run(root, plan, name, "llama31_8b", lambda c: model(_floor(root, c)), noise=0.002)
    outputs, _ = analysis.analyze(root)
    rows = [r for r in csv.DictReader(io.StringIO(outputs["tp_scaling.csv"])) if r["floor"] == "p0_floor_ms"]
    assert len(rows) == 3 and {r["verdict"] for r in rows} == {verdict}
    assert all(r["verdict_by_run"] == f"{verdict}|{verdict}" and r["tp"] == "2|4|8" for r in rows)


def test_q1_is_undetermined_when_the_runs_disagree(tmp_path):
    root, plan = _small_plan(tmp_path)
    _write_run(root, plan, "h100-a", "llama31_8b", lambda c: 0.9 + _floor(root, c) / 0.8, noise=0.002)
    _write_run(root, plan, "h100-b", "llama31_8b", lambda c: _floor(root, c) / 0.8, noise=0.002)
    outputs, _ = analysis.analyze(root)
    rows = [r for r in csv.DictReader(io.StringIO(outputs["tp_scaling.csv"])) if r["floor"] == "p0_floor_ms"]
    assert {r["verdict"] for r in rows} == {"undetermined"}


def test_q1_with_two_degrees_reports_the_residual_ratio(tmp_path):
    root, plan = _small_plan(tmp_path)
    for name in ("h100-a", "h100-b"):
        # A 3 ms fixed cost against a 1.2 ms proportional excess at TP = 4: r(8) / r(4) is about 0.86.
        _write_run(root, plan, name, "llama31_70b", lambda c: 3.0 + _floor(root, c) / 0.9, noise=0.002)
    outputs, _ = analysis.analyze(root)
    rows = {r["batch"]: r for r in csv.DictReader(io.StringIO(outputs["tp_scaling.csv"]))
            if r["floor"] == "p0_floor_ms" and r["workload"] == "llama31_70b"}
    assert rows["64"]["tp"] == "4|8" and rows["64"]["verdict"] == "closer to fixed"
    assert float(rows["64"]["mean_of_runs_midpoint"]) == pytest.approx(0.75)
    assert rows["1"]["primary"] == "True" and rows["1"]["verdict"] == "fixed per-step cost"



def _collectives(plan: dict, workload: str, custom_us: float, nccl_us: float, transport: list[str]) -> dict:
    """A benchmark section with the same per-op time on every rank and message size."""
    out = {}
    for tp in sorted({c["tp"] for c in plan["configs"] if c["workload"] == workload and c["tp"] > 1}):
        variants = {}
        for variant, us, used in (("custom", custom_us, True), ("pynccl", nccl_us, False)):
            messages = [{"batch": b, "bytes": 2 * b * 8192, "graph_us_per_op": us, "custom_kernel_used": used}
                        for b in (1, 16, 64)]
            variants[variant] = {"ranks": [{"rank": r, "messages": messages} for r in range(tp)]}
        out[str(tp)] = {"nccl_transport": transport, "variants": variants}
    return out


def test_q6_covers_every_nccl_degree_including_the_smallest(tmp_path):
    root, plan = _small_plan(tmp_path)
    # 70B starts at TP = 2, so the smallest degree has an nccl arm too. 161 AllReduces per step
    # (2L + 1, L = 80) that are 2000 / 161 us slower without the custom kernel predict +2 ms.
    benchmark = _collectives(plan, "llama31_70b", 10.0, 10.0 + 2000.0 / 161, ["x via P2P/CUMEM/read"])
    _write_run(root, plan, "h100-a", "llama31_70b",
               lambda c: _floor(root, c) / 0.8 + (2.0 if c["arm"] == "nccl" else 0.0), collectives=benchmark)
    outputs, _ = analysis.analyze(root)
    rows = [r for r in csv.DictReader(io.StringIO(outputs["overhead.csv"])) if r["nccl_minus_default_ms"]]
    expected = sorted((c["tp"], c["batch"]) for c in plan["configs"]
                      if c["workload"] == "llama31_70b" and c["arm"] == "nccl")
    assert 2 in {tp for tp, _ in expected}
    assert sorted((int(r["tp"]), int(r["batch"])) for r in rows) == expected
    for r in rows:
        assert float(r["nccl_minus_default_ms"]) == pytest.approx(2.0, rel=1e-6)
        assert float(r["nccl_predicted_delta_ms"]) == pytest.approx(2.0, rel=1e-6)
        assert float(r["nccl_measured_over_predicted"]) == pytest.approx(1.0, rel=1e-6)
    smallest = [r for r in rows if r["tp"] == r["k0"]]
    assert smallest and all(r["tp_overhead_ms"] == "" for r in smallest)


def test_nvls_counts_only_when_nccl_does_not_say_it_is_missing(tmp_path):
    root, plan = _small_plan(tmp_path)
    lines = ["NCCL INFO NVLS multicast support is not available on dev 0", "NCCL INFO Channel 00 via P2P/CUMEM/read"]
    _write_run(root, plan, "h100-a", "llama31_70b", lambda c: 5.0,
               collectives=_collectives(plan, "llama31_70b", 10.0, 20.0, lines))
    outputs, _ = analysis.analyze(root)
    seen = {r["nccl_transports"] for r in csv.DictReader(io.StringIO(outputs["collectives.csv"]))
            if r["variant"] == "custom"}
    assert seen == {"P2P/CUMEM"}


def test_q1_writes_each_runs_interval(tmp_path):
    root, plan = _small_plan(tmp_path)
    for name in ("h100-a", "h100-b"):
        _write_run(root, plan, name, "llama31_8b", lambda c: 0.9 + _floor(root, c) / 0.8, noise=0.002)
    outputs, _ = analysis.analyze(root)
    rows = [r for r in csv.DictReader(io.StringIO(outputs["tp_scaling.csv"])) if r["floor"] == "p0_floor_ms"]
    for r in rows:
        lo = [float(v) for v in r["fixed_a_ci95_lo_by_run"].split("|")]
        hi = [float(v) for v in r["fixed_a_ci95_hi_by_run"].split("|")]
        a = [float(v) for v in r["fixed_a_ms_by_run"].split("|")]
        assert len(lo) == len(hi) == len(a) == 2
        assert all(0 < x <= y <= z for x, y, z in zip(lo, a, hi))

def test_relative_fits_never_imply_more_than_peak_bandwidth():
    floor = [4.0, 2.0, 1.0]
    f, _ = analysis.fit_proportional(floor, [3.0, 1.5, 0.75])  # faster than the floor
    assert f == 1.0
    a, f, _ = analysis.fit_fixed(floor, [1.0 + 0.5 * x for x in floor])  # slope 0.5 would mean f = 2
    assert f == 1.0
    a, f, err = analysis.fit_fixed(floor, [0.7 + x / 0.8 for x in floor])
    assert a == pytest.approx(0.7) and f == pytest.approx(0.8) and err < 1e-9
    h, s, err = analysis.fit_mechanistic([1, 2, 4, 8], [0.0, 0.2, 0.4, 0.6],
                                         [0.3 + c + 8.0 / k for k, c in zip([1, 2, 4, 8], [0.0, 0.2, 0.4, 0.6])])
    assert h == pytest.approx(0.3) and s == pytest.approx(8.0) and err < 1e-9


@pytest.mark.parametrize("tamper, reason", [
    (lambda run: (run / "trials.jsonl").write_text((run / "trials.jsonl").read_text() + "\n{}"), "sha256"),
    (lambda run: (run / "notes.txt").write_text("x"), "not part of the run"),
])
def test_runs_that_do_not_verify_are_excluded(tmp_path, tamper, reason):
    root, plan = _small_plan(tmp_path)
    run = _write_run(root, plan, "h100-a", "llama31_8b", lambda c: 5.0)
    tamper(run)
    _, report = analysis.analyze(root)
    assert "excluded h100-a" in report and reason in report


def test_substituted_gpu_or_other_plan_is_excluded(tmp_path):
    root, plan = _small_plan(tmp_path)
    _write_run(root, plan, "h100-a", "llama31_8b", lambda c: 5.0, gpu_name="NVIDIA H200")
    run = _write_run(root, plan, "h100-b", "llama31_8b", lambda c: 5.0)
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["plan_sha256"] = "0" * 64
    (run / "manifest.json").write_text(json.dumps(manifest))
    _, report = analysis.analyze(root)
    assert "excluded h100-a" in report and "excluded h100-b" in report and "runs used: 0" in report


def test_warmup_and_failed_trials_are_never_averaged(tmp_path):
    root, plan = _small_plan(tmp_path)
    run = _write_run(root, plan, "h100-a", "llama31_8b", lambda c: 5.0)
    records = measure.protocol.read_trials(run / "trials.jsonl")
    for r in records:
        if r["warmup"]:
            r["phases"]["generate"]["t1"] += 100  # would add a lot of time if averaged
        if r["trial"] == plan["warmup_trials"]:
            r["preemptions"] = 3
    (run / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    manifest = json.loads((run / "manifest.json").read_text())
    measure.write_manifest(run, {k: v for k, v in manifest.items() if k not in ("schema", "trials", "trials_file",
                                                                                  "trials_sha256")})
    outputs, _ = analysis.analyze(root)
    rows = list(csv.DictReader(io.StringIO(outputs["summary.csv"])))
    row = next(r for r in rows if r["id"] == "h100-llama31-8b-tp1-default-b1")
    assert float(row["itl_ms"]) == pytest.approx(5.0, rel=1e-6)
    assert int(row["good_trials"]) == plan["trials"] - 1


def test_tp1_is_compared_with_the_committed_single_gpu_summary(tmp_path, monkeypatch):
    root, plan = _small_plan(tmp_path)
    earlier = tmp_path / "gpu-energy-workloads"
    earlier.mkdir()
    (earlier / "summary.csv").write_text((PAPER / "data" / "gpu-energy-workloads" / "summary.csv").read_text())
    _write_run(root, plan, "h100-a", "llama31_8b", lambda c: 7.0)
    monkeypatch.chdir(root)  # a relative data path must find the earlier summary too
    outputs, _ = analysis.analyze(Path("."))
    rows = {r["id"]: r for r in csv.DictReader(io.StringIO(outputs["consistency.csv"]))
            if r["check"] == "tp1_vs_gpu_energy_workloads"}
    assert set(rows) == {"h100-llama31-8b-tp1-default-b1", "h100-llama31-8b-tp1-default-b16"}
    # The earlier H100 Llama-3.1-8B decode step at batch 1 and a 128-token prompt was 0.00738944 s.
    row = rows["h100-llama31-8b-tp1-default-b1"]
    assert float(row["reference"]) == pytest.approx(7.38944)
    assert float(row["difference"]) == pytest.approx(7.0 / 7.38944 - 1, rel=1e-6)


def test_check_mode_detects_a_stale_summary(tmp_path):
    root, plan = _small_plan(tmp_path)
    _write_run(root, plan, "h100-a", "llama31_8b", lambda c: 5.0)
    assert analysis.main(["--data", str(root)]) == 0
    assert analysis.main(["--data", str(root), "--check"]) == 0
    (root / "summary.csv").write_text("stale\n")
    assert analysis.main(["--data", str(root), "--check"]) == 1
