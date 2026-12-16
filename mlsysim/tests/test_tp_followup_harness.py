"""Tests for the follow-up TP decode test's plan and runner (paper/scripts/tp_followup/).

vLLM, CUDA and NVML cannot run here. The engine child and the parent run in-process
against the fakes in ``tp_followup_fakes``, with the probe plugin loaded the way
vLLM loads it. Multi-rank logic (spans, knob checks, profile summaries) is checked
on synthetic data with known answers.
"""

from __future__ import annotations

import copy
import gzip
import importlib
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest

from tests import tp_followup_fakes as fakes

ROOT = Path(__file__).resolve().parents[1]
FOLLOW = ROOT / "paper" / "scripts" / "tp_followup"
PLAN_PATH = ROOT / "paper" / "data" / "gpu-tp-followup" / "plan.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def restore_environment():
    """The engine child sets the plan's environment in this process; put it back after each test."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture
def harness(monkeypatch):
    """measure.py with fake torch and NVML, and a fresh probe package; returns (measure, reset_vllm)."""
    for name in [n for n in sys.modules if n == "tp_decode_probe" or n.startswith("tp_decode_probe.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(FOLLOW / "probe"))
    torch = fakes.fake_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "pynvml", fakes.fake_pynvml())
    fakes.FakeLibcuda(fakes.Clock).install(monkeypatch)
    fakes.Clock.gpu_ms = 0.0
    measure = _load("tp_followup_measure", FOLLOW / "measure.py")
    record = {}

    def reset_vllm():
        """A fresh process: new probe package state and new vLLM classes."""
        for name in [n for n in sys.modules if n.startswith("tp_decode_probe.runtime")]:
            del sys.modules[name]
        probe = importlib.import_module("tp_decode_probe")
        for name, mod in fakes.fake_vllm_064(torch, probe.register, record).items():
            monkeypatch.setitem(sys.modules, name, mod)

    reset_vllm()
    return measure, reset_vllm, record


def small_plan(tmp_path: Path, ids: list[str], **changes) -> Path:
    plan = json.loads(PLAN_PATH.read_text())
    plan.update(idle_seconds=0.01, phase_min_seconds=0.01, counter_probe_seconds=0.01, trials=2, warmup_trials=1)
    plan["boards"] = {**plan["boards"], "idle_seconds": 0.01}
    plan["cpu_benchmark"] = {"loop_iterations": 1000}
    plan["probe"] = {**plan["probe"], "span_generations": 3, "sleep_calibration_repeats": 3}
    plan["configs"] = [c for c in plan["configs"] if c["id"] in ids]
    plan.update(changes)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


TP1 = ["a100-v064-llama31-8b-tp1-b1-128x512-base", "a100-v064-llama31-8b-tp1-b64-128x512-base",
       "a100-v064-llama31-8b-tp1-b1-128x512-drv0p5", "a100-v064-llama31-8b-tp1-b1-128x512-drv1p0",
       "a100-v064-llama31-8b-tp1-b1-128x512-again", "a100-v064-llama31-8b-tp1-b1-128x512-sleep"]


# --------------------------------------------------------------------------- plan


def test_plan_file_matches_its_builder():
    builder = _load("tp_followup_build_plan", FOLLOW / "build_plan.py")
    assert builder.main(["--check"]) == 0


def test_plan_is_valid_and_has_the_declared_blocks(harness):
    measure, _, _ = harness
    plan = measure.load_plan(PLAN_PATH)
    count = {}
    for c in plan["configs"]:
        count[(c["pod_type"], c["version"])] = count.get((c["pod_type"], c["version"]), 0) + 1
    assert count == {("H100-A", "v064"): 22, ("H100-A", "v035"): 22, ("H100-B", "v064"): 20,
                     ("A100", "v064"): 17, ("H200", "v064"): 17}
    f2 = next(c for c in plan["configs"] if c["id"] == plan["rules"]["f2_config"])
    assert (f2["tp"], f2["batch"], f2["workload"], f2["max_model_len"]) == (8, 1, "llama31_70b", 1024)
    for c in plan["configs"]:
        assert c["profile"] == (c["knob"]["kind"] == "none" and c["id"].endswith("-base"))
        if c["block"] == "anchor70b":
            assert c["max_model_len"] == 2048 and c["tp"] == 4
        else:
            assert c["max_model_len"] == 1024
    first = json.loads((ROOT / "paper" / "data" / "gpu-tp-decode" / "plan.json").read_text())
    for key in ("llama31_8b", "llama31_70b"):
        assert plan["workloads"][key]["weights_sha256"] == first["workloads"][key]["weights_sha256"]
        assert plan["workloads"][key]["hf_revision"] == first["workloads"][key]["hf_revision"]
        assert "swap_space" not in plan["workloads"][key]["vllm"]


def test_plan_problems_catch_bad_configs(harness):
    measure, _, _ = harness
    plan = json.loads(PLAN_PATH.read_text())
    bad = copy.deepcopy(plan)
    c = bad["configs"][0]
    c["knob"] = {"kind": "worker_delay", "ms": 1.0}  # TP 1 and profiled
    bad["configs"].append(dict(bad["configs"][1]))  # duplicate id
    problems = measure.plan_problems(bad)
    assert any("worker delay needs TP >= 2" in p for p in problems)
    assert any("only configurations without a knob are profiled" in p for p in problems)
    assert any("missing or duplicated" in p for p in problems)
    assert measure.plan_problems(plan) == []


def test_engine_order_alternates_versions_and_mirrors(harness):
    measure, _, _ = harness
    plan = measure.load_plan(PLAN_PATH)
    one, two = measure.engine_plan(plan, "H100-A", 1), measure.engine_plan(plan, "H100-A", 2)
    assert len(one) == len(two) == 16
    first_versions = {(e["workload"], e["tp"], e["max_model_len"]): e["version"] for e in one[::2]}
    assert first_versions[("llama31_8b", 1, 1024)] == "v064" and first_versions[("llama31_8b", 2, 1024)] == "v035"
    assert first_versions[("llama31_70b", 4, 2048)] == "v064" and first_versions[("llama31_70b", 8, 1024)] == "v035"
    mirrored = {(e["workload"], e["tp"], e["max_model_len"]): e["version"] for e in two[::2]}
    assert all(mirrored[k] != v for k, v in first_versions.items())
    assert [e["tp"] for e in two if e["workload"] == "llama31_8b"][::2] == [8, 4, 2, 1]
    tp8 = next(e for e in one if e["tp"] == 8 and e["workload"] == "llama31_8b")
    assert [c.rsplit("-", 1)[1] for c in tp8["configs"]] == ["base", "base", "drv0p5", "drv1p0", "again", "wrk1p0",
                                                            "sleep"]
    assert "b1-" in tp8["configs"][0] and "b64-" in tp8["configs"][1]
    for pod in ("A100", "H200", "H100-B"):
        assert {e["version"] for e in measure.engine_plan(plan, pod, 1)} == {"v064"}
    for engines in (one, two):
        ids = [cid for e in engines for cid in e["configs"]]
        assert sorted(ids) == sorted(c["id"] for c in plan["configs"] if c["pod_type"] == "H100-A")


def test_engine_settings_per_version(harness):
    measure, _, _ = harness
    plan = measure.load_plan(PLAN_PATH)
    w70 = plan["workloads"]["llama31_70b"]
    old = measure.engine_settings(plan, w70, "v064", 2, 1024, "H100")
    new = measure.engine_settings(plan, w70, "v035", 1, 2048, "H100")
    assert old["swap_space"] == 0 and old["gpu_memory_utilization"] == 0.95 and old["max_model_len"] == 1024
    assert "swap_space" not in new and "distributed_executor_backend" not in new and new["max_model_len"] == 2048
    assert new["enable_chunked_prefill"] is False and new["enable_prefix_caching"] is False


# --------------------------------------------------------------------------- multi-rank logic


def _rank_steps(forward: list[float], launch_wait: float, period: float, n: int, prefill: bool = True):
    steps = []
    t = 0.0
    if prefill:
        steps.append([t, None, None, t + 6.0, 0])
        t += 6.5
    for _ in range(n):
        steps.append([t, t + launch_wait, t + launch_wait + forward.pop(0), t + period - 0.01, 1])
        t += period
    return steps


def test_span_summary_takes_the_minimum_rank_per_step():
    measure = _load("tp_followup_measure_plain", FOLLOW / "measure.py")
    n = 10
    ranks = [{"rank": 0, "steps": _rank_steps([2.5] * n, 0.1, 3.0, n)},
             {"rank": 1, "steps": _rank_steps([2.0, 2.6] * (n // 2), 0.4, 3.0, n)},
             {"rank": 2, "steps": _rank_steps([2.6, 2.1] * (n // 2), 0.3, 3.0, n)}]
    out = measure.span_summary(ranks, n)
    assert out["decode_steps"] == n and out["other_steps"] == 1
    assert out["t_ms"] == pytest.approx(3.0)
    assert out["gm_ms"] == pytest.approx(2.05)
    assert out["min_rank_counts"] == {"0": 0, "1": 5, "2": 5}
    assert out["entry_to_launch_ms_by_rank"]["1"] == pytest.approx(0.4)
    ranks[2]["steps"].pop()
    assert "different step counts" in measure.span_summary(ranks, n)["error"]


def test_span_summary_finds_the_launch_calls_part_of_gm():
    # The kernels take 5.0 ms on both ranks and end together. Rank 0 launches first with a 0.7 ms call,
    # rank 1 launches 0.1 ms later with a 0.4 ms call and waits 0.2 ms inside the graph. Gm is rank 1's
    # 5.6 ms. Without the calls the shortest span is rank 0's 5.0 ms, so the call's part of Gm is 0.6 ms.
    measure = _load("tp_followup_measure_plain", FOLLOW / "measure.py")
    n = 10
    ranks = [{"rank": r, "steps": [[*s, call] for s in _rank_steps([span] * n, 0.1, 7.0, n, prefill=False)]}
             for r, span, call in ((0, 5.7, 0.7), (1, 5.6, 0.4))]
    out = measure.span_summary(ranks, n)
    assert out["gm_ms"] == pytest.approx(5.6) and out["min_rank_counts"] == {"0": 0, "1": n}
    assert out["launch_ms"] == pytest.approx(0.6)
    assert out["launch_ms_by_rank"] == {"0": pytest.approx(0.7), "1": pytest.approx(0.4)}
    one = measure.span_summary(ranks[:1], n)
    assert one["launch_ms"] == pytest.approx(0.7)  # at TP 1 it is the call itself
    ranks[0]["steps"][3][5] = None
    assert measure.span_summary(ranks, n)["launch_ms"] is None


def test_span_summary_uses_the_longest_decode_run():
    """L1 (2026-12-12): vLLM 0.35.0 at batch 64 ran one decode step between its prefill chunks."""
    measure = _load("tp_followup_measure_plain3", FOLLOW / "measure.py")
    n = 10

    def chunked(stray: bool):
        prefill = [[0.0, None, None, 1.0, 0], [1.0, 1.1, 1.5, 1.6, 1 if stray else 0], [1.6, None, None, 2.0, 0]]
        decode = _rank_steps([2.5] * n, 0.1, 3.0, n, prefill=False)
        return prefill + [[s[0] + 2.0, s[1] + 2.0, s[2] + 2.0, s[3] + 2.0, s[4]] for s in decode]

    for stray in (False, True):
        out = measure.span_summary([{"rank": 0, "steps": chunked(stray)}, {"rank": 1, "steps": chunked(stray)}], n)
        assert "error" not in out
        assert out["decode_steps"] == n and out["other_steps"] == 3 and out["stray_decode_steps"] == int(stray)
        assert out["t_ms"] == pytest.approx(3.0) and out["gm_ms"] == pytest.approx(2.5)
    short = [[0.0, None, None, 1.0, 0], *_rank_steps([2.5] * 4, 0.1, 3.0, 4, prefill=False),
             [13.0, None, None, 14.0, 0], *_rank_steps([2.5] * 4, 0.1, 3.0, 4, prefill=False)]
    assert "4 consecutive decode steps" in measure.span_summary([{"rank": 0, "steps": short}], n)["error"]


def test_knob_problems_find_misplaced_delays():
    measure = _load("tp_followup_measure_plain2", FOLLOW / "measure.py")
    ok = {"steps": 10, "replays": 9, "delays": 0, "sleeps": 0, "errors": 0, "overflow": 0}
    worker = {"knob": {"kind": "worker_delay", "ms": 1.0}, "tp": 4}
    delta = {0: dict(ok), 1: dict(ok), **{s: {**ok, "delays": 10} for s in (2, 3, 4)}}
    assert measure.knob_problems(worker, delta) == []
    delta[1]["delays"] = 10
    assert measure.knob_problems(worker, delta) == ["rank 0: 10 delays where none were set"]
    driver = {"knob": {"kind": "driver_delay", "ms": 1.0}, "tp": 2}
    delta = {0: {**ok, "delays": 9}, 1: dict(ok), 2: {**ok, "errors": 2}}
    assert measure.knob_problems(driver, delta) == ["engine step: 9 delays in 10 steps", "rank 1: 2 probe errors"]
    sleep = {"knob": {"kind": "gpu_sleep", "ms": None}, "tp": 1}
    assert measure.knob_problems(sleep, {0: dict(ok), 1: dict(ok)}) == ["rank 0: 0 GPU sleeps in 10 steps"]
    assert measure.knob_problems(sleep, {0: dict(ok)}) == ["rank 0: no steps"]


def test_replay_problems_need_one_graph_per_added_step():
    measure = _load("tp_followup_measure_plain3", FOLLOW / "measure.py")
    # 8 then 16 tokens; prefill replays 33 piecewise graphs in both, decode one full graph per step
    short = {0: {"steps": 8}, 1: {"steps": 8, "replays": 33 + 7}, 2: {"steps": 8, "replays": 33 + 7}}
    long = {0: {"steps": 16}, 1: {"steps": 16, "replays": 33 + 15}, 2: {"steps": 16, "replays": 33 + 15}}
    assert measure.replay_problems(short, long, 2) == []
    piecewise = {**long, 2: {"steps": 16, "replays": 33 * 16}}  # rank 1 decodes piecewise
    assert measure.replay_problems({**short, 2: {"steps": 8, "replays": 33 * 8}}, piecewise, 2) == [
        "rank 1: 264 more graph replays for 8 more steps, expected one per decode step (is the decode CUDA graph "
        "full?)"]
    stalled = {0: {"steps": 16}, 1: short[1]}  # rank 0 took no steps in the longer generation
    assert measure.replay_problems(short, stalled, 1)[0].startswith("rank 0: 0 more graph replays for 0 more steps")


def test_profile_summary_counts_collectives_at_their_minimum(tmp_path):
    summary = _load("tp_followup_profile_summary", FOLLOW / "profile_summary.py")

    def trace(rank: int, gather_us: float, forward_busy: list[float]):
        events, t = [], 0.0
        for i, busy in enumerate(forward_busy):
            corr = i + 1
            events.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaGraphLaunch", "ts": t - 3, "dur": 2,
                           "args": {"correlation": corr}})
            events.append({"ph": "X", "cat": "kernel", "name": "gemv", "ts": t, "dur": busy,
                           "args": {"correlation": corr}})
            events.append({"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "ts": t + busy + 50,
                           "dur": 100, "args": {"correlation": corr}})
            end = t + busy + 150
            events.append({"ph": "X", "cat": "kernel", "name": "lm_head_gemm", "ts": end + 10, "dur": 100,
                           "args": {"correlation": 900 + corr}})
            events.append({"ph": "X", "cat": "kernel", "name": "ncclDevKernel_Gather", "ts": end + 120,
                           "dur": gather_us, "args": {"correlation": 950 + corr}})
            if rank == 0:  # sampling's copy to the host, then the next step's input broadcast
                events.append({"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pageable)",
                               "ts": end + 130 + gather_us, "dur": 10, "args": {"correlation": 980 + corr}})
            events.append({"ph": "X", "cat": "kernel", "name": "ncclDevKernel_Broadcast", "ts": end + 600,
                           "dur": 40 if rank == 0 else 15, "args": {"correlation": 990 + corr}})
            t += 3000.0
        path = tmp_path / f"rank{rank}.pt.trace.json.gz"
        with gzip.open(path, "wt") as handle:
            json.dump({"traceEvents": events}, handle)
        return path

    paths = [trace(0, 300.0, [2000.0, 2100.0, 2000.0]), trace(1, 20.0, [1900.0, 2200.0, 2050.0])]
    out = summary.summarize(paths)
    assert out["steps"] == 3 and out["graph_steps_by_rank"] == {0: 3, 1: 3}
    # forward busy: the GEMV plus the AllReduce kernel, minimum over ranks per step (2000, 2200, 2100 µs)
    assert out["forward_busy_ms"] == pytest.approx((min(2100, 2000) + min(2200, 2300) + min(2100, 2150)) / 3 / 1000)
    # outside: lm_head 100 + gather at the minimum 20 + D2H 10 (tail), broadcast at the minimum 15 (pre)
    assert out["outside_tail_ms"] == pytest.approx(0.130)
    assert out["outside_pre_ms"] == pytest.approx(0.015)
    assert out["outside_ms"] == pytest.approx(0.145)
    assert out["gap_collectives_rank0_ms"] == pytest.approx(0.340)
    assert out["gap_collectives_min_ms"] == pytest.approx(0.035)
    assert out["period_ms"] == pytest.approx(3.0)


# --------------------------------------------------------------------------- engine child, end to end


def _engine_args(measure, plan_path, out, traces, ids, tp=1, version="v064", workload="llama31_8b"):
    argv = ["--engine", "--plan", str(plan_path), "--version", version, "--workload", workload, "--tp", str(tp),
            "--max-model-len", "1024", "--placement", "low", "--out", str(out), "--trace-dir", str(traces)]
    for cid in ids:
        argv += ["--config", cid]
    parser_args = types.SimpleNamespace()
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", action="store_true")
    for flag in ("--plan", "--out", "--trace-dir"):
        parser.add_argument(flag, type=Path)
    parser.add_argument("--version")
    parser.add_argument("--workload")
    parser.add_argument("--tp", type=int)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--placement")
    parser.add_argument("--config", action="append", default=[])
    parser_args = parser.parse_args(argv)
    return parser_args


def test_engine_child_end_to_end(harness, tmp_path, monkeypatch):
    measure, _, record = harness
    plan_path = small_plan(tmp_path, TP1)
    out, traces = tmp_path / "run", tmp_path / "traces"
    out.mkdir()
    traces.mkdir()
    args = _engine_args(measure, plan_path, out, traces, TP1)
    calls = []
    for name in ("measure_config", "profile_config"):
        monkeypatch.setattr(measure, name, lambda *a, _f=getattr(measure, name), _n=name: (calls.append(
            (_n, a[3]["id"])), _f(*a))[1])
    assert measure.run_engine(args) == 0
    # Every configuration is measured before the first profile window (L1, 2026-12-12).
    assert calls == [("measure_config", c) for c in TP1] + [("profile_config", c) for c in TP1[:2]]
    assert record["settings"]["swap_space"] == 0 and "distributed_executor_backend" not in record["settings"]
    details = json.loads((out / ".engine-v064-llama31_8b-tp1-len1024.json").read_text())
    assert "probe_problems" not in details and details["kv_capacity_tokens"] == 4096 * 16
    assert details["ranks"][0]["attention"] == ["FLASH_ATTN"]
    assert details["ranks"][0]["launch_gate"] == {"ready": True, "error": None, "self_test_ms": pytest.approx(2.0)}
    trials = read_jsonl(out / "trials.jsonl")
    assert len(trials) == 6 * 3 and all(t["status"] == "ok" for t in trials)
    assert all(t["preemptions"] == 0 for t in trials)
    for cid in TP1:
        extra = details["config_details"][cid]
        assert "error" not in extra, extra.get("error")
        assert extra["knob_problems"] == []
        assert extra["cpu_benchmark"]["iterations"] == 1000
    sleep = details["config_details"][TP1[-1]]
    assert sleep["sleep_cycles"] == 1_000_000 and sleep["sleep_ms"] == pytest.approx(1.0)
    drv = details["config_details"][TP1[3]]
    assert drv["knobs"]["driver_delay_ns"] == 1_000_000
    assert drv["probe_delta"]["0"]["delays"] == drv["probe_delta"]["0"]["steps"] > 0
    spans = read_jsonl(out / "spans.jsonl")
    assert len(spans) == 6 * 3
    for line in spans:
        assert "error" not in line, line
        assert line["decode_steps"] == 512 and line["other_steps"] == 1
        assert isinstance(line["client_ms"], float)
        # The fake GPU clock moves only on GPU work: host delays leave T alone, the GPU sleep adds 1 ms to T and Gm.
        sleep = 1.0 if line["config_id"].endswith("sleep") else 0.0
        assert line["t_ms"] == pytest.approx(2.25 + sleep)
        assert line["gm_ms"] == pytest.approx(2.0 + sleep)
    raw = json.loads(gzip.open(traces / "spans" / f"{TP1[0]}.json.gz").read())
    assert len(raw) == 3 and len(raw[0][0]["steps"]) == 513
    profiles = read_jsonl(out / "profiles.jsonl")
    assert [p["config_id"] for p in profiles] == TP1[:2]
    for p in profiles:
        assert "error" not in p, p
        s = p["summary"]
        assert p["first_step"] == 224 and s["steps"] == 64
        assert s["forward_busy_ms"] == pytest.approx(2.0)
        assert s["outside_tail_ms"] == pytest.approx(0.16) and s["outside_pre_ms"] == pytest.approx(0.03)
        assert s["period_ms"] == pytest.approx(2.25)


def test_engine_child_refuses_when_the_probe_is_missing(harness, tmp_path, monkeypatch):
    measure, _, _ = harness
    monkeypatch.setattr(sys.modules["vllm"].LLM, "get_tokenizer", sys.modules["vllm"].LLM.get_tokenizer)
    probe = importlib.import_module("tp_decode_probe")
    monkeypatch.setattr(probe, "register", lambda: None)  # a vLLM that never loads the plugin
    torch = sys.modules["torch"]
    for name, mod in fakes.fake_vllm_064(torch, lambda: None, {}).items():
        monkeypatch.setitem(sys.modules, name, mod)
    plan_path = small_plan(tmp_path, TP1[:1])
    out, traces = tmp_path / "run", tmp_path / "traces"
    out.mkdir()
    traces.mkdir()
    assert measure.run_engine(_engine_args(measure, plan_path, out, traces, TP1[:1])) == 0
    details = json.loads((out / ".engine-v064-llama31_8b-tp1-len1024.json").read_text())
    problems = details["probe_problems"]
    assert "no process loaded the probe plugin" in problems
    assert "engine step: no process claimed its slot" in problems and "rank 0: no process claimed its slot" in problems
    assert any(p.startswith("the workers could not report probe details") for p in problems)
    trials = read_jsonl(out / "trials.jsonl")
    assert len(trials) == 3 and all(t["status"] == "failed" for t in trials)
    assert not (out / "spans.jsonl").exists()


def test_engine_child_refuses_when_the_launch_gate_fails(harness, tmp_path, monkeypatch):
    measure, _, _ = harness
    fakes.FakeLibcuda(fakes.Clock, self_test_ms=0.0).install(monkeypatch)  # the stream does not wait
    plan_path = small_plan(tmp_path, TP1[:1])
    out, traces = tmp_path / "run", tmp_path / "traces"
    out.mkdir()
    traces.mkdir()
    assert measure.run_engine(_engine_args(measure, plan_path, out, traces, TP1[:1])) == 0
    details = json.loads((out / ".engine-v064-llama31_8b-tp1-len1024.json").read_text())
    assert any(p.startswith("rank 0: the launch gate failed its self-test") and "did not wait" in p
               for p in details["probe_problems"])
    trials = read_jsonl(out / "trials.jsonl")
    assert len(trials) == 3 and all(t["status"] == "failed" for t in trials)
    assert not (out / "spans.jsonl").exists()


# --------------------------------------------------------------------------- parent, end to end


def test_parent_runs_engines_in_order_and_writes_the_manifest(harness, tmp_path, monkeypatch):
    measure, reset_vllm, _ = harness
    ids = TP1[:2] + TP1[4:5]
    plan_path = small_plan(tmp_path, ids)
    out, traces = tmp_path / "run", tmp_path / "traces"
    calls = []

    def fake_run_child(command, env, limit_s, done_marker, keep=None):
        calls.append(command)
        script = Path(command[1]).name
        if command[1] == "-c":  # the launch gate's check
            gate = {"ready": True, "error": None, "gpus": [{"ready": True, "error": None, "self_test_ms": 2.0}]}
            return {"exit_code": 0, "finished": True, "timed_out": False, "seconds": 0.1, "kept": [],
                    "output_tail": "torch says hello\nLAUNCH_GATE " + json.dumps(gate) + "\n"}
        if script == "bandwidth.py":
            Path(command[command.index("--out") + 1]).write_text(json.dumps({"gpus": [], "torch": "fake"}))
        elif "--engine" in command:
            reset_vllm()  # a new process
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", env["CUDA_VISIBLE_DEVICES"])
            assert measure.main(command[2:]) == 0
        return {"exit_code": 0, "finished": True, "timed_out": False, "seconds": 0.1, "output_tail": "", "kept": []}

    class FakeSampler:
        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    def fake_start_sampler(python, path, interval_s):
        calls.append([python, "sampler.py", str(path)])
        return FakeSampler()

    monkeypatch.setattr(measure.first, "_run_child", fake_run_child)
    monkeypatch.setattr(measure, "start_sampler", fake_start_sampler)
    monkeypatch.setattr(measure, "_env_packages", lambda python: {"vllm": "0.6.4.post1"})
    argv = ["--plan", str(plan_path), "--pod-type", "A100", "--run", "2", "--out", str(out), "--trace-dir",
            str(traces), "--python", f"v064={sys.executable}"]
    for cid in ids:
        argv += ["--config", cid]
    sys.modules["pynvml"].nvmlDeviceGetName = lambda h: "NVIDIA A100-SXM4-80GB"
    assert measure.main(argv) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["order"] == "down" and manifest["placement"] == "high"
    assert manifest["files_sha256"]["trials.jsonl"] and manifest["files_sha256"]["spans.jsonl"]
    assert len(manifest["trials"]) == 3 * 3 and all(t["status"] == "ok" for t in manifest["trials"])
    engine = manifest["engines"][0]
    assert engine["configs"] == [TP1[1], TP1[0], TP1[4]]  # down: batch 64 first, then the controls
    assert engine["gpu_indices"] == [7]  # high placement
    assert [Path(c[1]).name for c in calls[:3]] == ["sampler.py", "-c", "bandwidth.py"]
    assert calls[1][-1] == str(Path(measure.__file__).parent / "probe")
    assert manifest["launch_gate"]["v064"]["ready"] is True
    assert "aborted" not in manifest and manifest["finished_utc"]


@pytest.mark.parametrize("answer", ["timed out", "not ready"])
def test_parent_refuses_when_the_launch_gate_check_fails(harness, tmp_path, monkeypatch, answer):
    measure, _, _ = harness
    plan_path = small_plan(tmp_path, TP1[:1])
    out, traces = tmp_path / "run", tmp_path / "traces"
    calls = []

    def fake_run_child(command, env, limit_s, done_marker, keep=None):
        calls.append(command)
        if answer == "timed out":
            return {"exit_code": -9, "finished": False, "timed_out": True, "seconds": limit_s, "kept": [],
                    "output_tail": "importing torch\n"}
        gate = {"ready": False, "error": "RuntimeError('the stream did not wait')", "gpus": []}
        return {"exit_code": 0, "finished": True, "timed_out": False, "seconds": 0.1, "kept": [],
                "output_tail": "LAUNCH_GATE " + json.dumps(gate) + "\n"}

    class FakeSampler:
        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(measure.first, "_run_child", fake_run_child)
    monkeypatch.setattr(measure, "start_sampler", lambda python, path, interval_s: FakeSampler())
    monkeypatch.setattr(measure, "_env_packages", lambda python: {"vllm": "0.6.4.post1"})
    sys.modules["pynvml"].nvmlDeviceGetName = lambda h: "NVIDIA A100-SXM4-80GB"
    argv = ["--plan", str(plan_path), "--pod-type", "A100", "--run", "2", "--out", str(out), "--trace-dir",
            str(traces), "--python", f"v064={sys.executable}", "--config", TP1[0]]
    assert measure.main(argv) == 2
    assert [c[1] for c in calls] == ["-c"]  # no bandwidth probe and no engine
    manifest = json.loads((out / "manifest.json").read_text())
    reason = "ran out of time" if answer == "timed out" else "did not wait"
    assert len(manifest["aborted"]) == 1 and "launch gate failed" in manifest["aborted"][0]
    assert reason in manifest["aborted"][0] and manifest["finished_utc"]


def test_parent_refuses_wrong_gpus_or_cpu(harness, tmp_path):
    measure, _, _ = harness
    plan_path = small_plan(tmp_path, TP1[:1])
    out, traces = tmp_path / "run", tmp_path / "traces"
    argv = ["--plan", str(plan_path), "--pod-type", "A100", "--out", str(out), "--trace-dir", str(traces),
            "--python", f"v064={sys.executable}", "--expect-cpu", "AMD EPYC 7742 64-Core Processor"]
    assert measure.main(argv) == 2  # the fake GPUs are H100s, and this Mac has another CPU
    manifest = json.loads((out / "manifest.json").read_text())
    assert any("plan expects 'NVIDIA A100-SXM4-80GB'" in p for p in manifest["aborted"])
    assert any("expected 'AMD EPYC" in p for p in manifest["aborted"])


V035 = ["h100a-v035-llama31-8b-tp1-b1-128x512-base", "h100a-v035-llama31-8b-tp1-b64-128x512-base",
        "h100a-v035-llama31-8b-tp1-b1-128x512-drv1p0", "h100a-v035-llama31-8b-tp1-b1-128x512-sleep"]


def test_engine_child_v035_end_to_end(harness, tmp_path, monkeypatch):
    measure, _, record = harness
    monkeypatch.setenv("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")  # left in the pod's shell by mistake
    probe = importlib.import_module("tp_decode_probe")
    runtime = importlib.import_module("tp_decode_probe.runtime")
    monkeypatch.setattr(runtime.multiprocessing, "parent_process", lambda: object())  # the engine-core process
    # 4000 blocks of 16 hold 64,000 tokens: enough for batch 1, short of 64 x 1024 for batch 64.
    for name, mod in fakes.fake_vllm_035(sys.modules["torch"], probe.register, record, gpu_blocks=4000).items():
        monkeypatch.setitem(sys.modules, name, mod)
    plan_path = small_plan(tmp_path, V035)
    out, traces = tmp_path / "run", tmp_path / "traces"
    out.mkdir()
    traces.mkdir()
    assert measure.run_engine(_engine_args(measure, plan_path, out, traces, V035, version="v035")) == 0
    assert "swap_space" not in record["settings"] and "VLLM_ATTENTION_BACKEND" not in os.environ
    details = json.loads((out / ".engine-v035-llama31_8b-tp1-len1024.json").read_text())
    assert "probe_problems" not in details
    assert details["facts"]["async_scheduling"] is True and details["kv_capacity_tokens"] == 64_000
    trials = read_jsonl(out / "trials.jsonl")
    by = {cid: [t for t in trials if t["config_id"] == cid] for cid in V035}
    assert all(t["status"] == "failed" and "the check needs 65536" in t["error"] for t in by[V035[1]])
    for cid in (V035[0], V035[2], V035[3]):
        assert len(by[cid]) == 3 and all(t["status"] == "ok" and t["preemptions"] is None for t in by[cid])
        assert "request_itl_ms" not in by[cid][-1]["phases"]["generate"]
        assert details["config_details"][cid]["knob_problems"] == []
    spans = read_jsonl(out / "spans.jsonl")
    assert sorted({s["config_id"] for s in spans}) == sorted([V035[0], V035[2], V035[3]])
    for line in spans:
        assert "error" not in line, line
        assert line["probe_errors"] == 0 and line["probe_overflow"] == 0
        assert line["decode_steps"] == 511 and line["other_steps"] == 1  # the piecewise prefill replays three graphs
        sleep = 1.0 if line["config_id"].endswith("sleep") else 0.0
        assert line["t_ms"] == pytest.approx(2.25 + sleep)
        assert line["gm_ms"] == pytest.approx(2.0 + sleep)
    profiles = read_jsonl(out / "profiles.jsonl")
    assert [p["config_id"] for p in profiles] == [V035[0]]
    assert profiles[0]["probe_errors"] == 0 and profiles[0]["summary"]["forward_busy_ms"] == pytest.approx(2.0)


def test_a_probe_error_marks_its_span_generation(harness, tmp_path, monkeypatch):
    measure, _, record = harness
    probe = importlib.import_module("tp_decode_probe")
    runtime = importlib.import_module("tp_decode_probe.runtime")
    monkeypatch.setattr(runtime.multiprocessing, "parent_process", lambda: object())
    for name, mod in fakes.fake_vllm_035(sys.modules["torch"], probe.register, record).items():
        monkeypatch.setitem(sys.modules, name, mod)
    original, fired = runtime.Probe.after_replay, []

    def faulty(self):  # one hook error in the first span generation, after its spans are complete
        original(self)
        if self.step_index == 5 and not fired:
            fired.append(True)
            raise RuntimeError("injected")

    monkeypatch.setattr(runtime.Probe, "after_replay", faulty)
    plan_path = small_plan(tmp_path, V035[:1])
    out, traces = tmp_path / "run", tmp_path / "traces"
    out.mkdir()
    traces.mkdir()
    assert measure.run_engine(_engine_args(measure, plan_path, out, traces, V035[:1], version="v035")) == 0
    spans = read_jsonl(out / "spans.jsonl")
    assert spans[0]["probe_errors"] == 1 and spans[0]["gm_ms"] == pytest.approx(2.0) and "error" in spans[0]
    assert len(spans) > 1 and all(s["probe_errors"] == 0 and "error" not in s for s in spans[1:])
