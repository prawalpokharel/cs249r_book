"""Tests for the L1 checks and gates of the follow-up TP decode test.

The check engines run in-process against the fakes in ``tp_followup_fakes``. The
fake vLLM honours ``VLLM_PLUGINS`` the way vLLM does, and the fake 0.35.0 engine can
report iteration records the way vLLM's iteration timer does. The gates run on a
synthetic L1 job with known answers, then on copies with one thing broken.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
import types
from pathlib import Path

import pytest

from tests import test_tp_followup_analysis as synthetic
from tests import tp_followup_fakes as fakes

ROOT = Path(__file__).resolve().parents[1]
FOLLOW = ROOT / "paper" / "scripts" / "tp_followup"
DATA = ROOT / "paper" / "data" / "gpu-tp-followup"
L1_PLAN = DATA / "l1-plan.json"
JOB = "l1-l1-T-run1"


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


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def l1_id(version: str, tp: int) -> str:
    return f"l1-{version}-llama31-8b-tp{tp}-b1-128x512-base"


# --------------------------------------------------------------------------- pure parts


@pytest.fixture(scope="module")
def checks():
    return _load("tp_followup_l1_checks", FOLLOW / "l1_checks.py")


@pytest.fixture(scope="module")
def gates():
    return _load("tp_followup_l1_gates", FOLLOW / "l1_gates.py")


def test_check_engines_alternate_and_time_only_035(checks):
    plan = json.loads(L1_PLAN.read_text())
    engines = checks.check_engines(plan, "L1")
    for version in ("v064", "v035"):
        for tp in (1, 2):
            mine = [e for e in engines if e["version"] == version and e["tp"] == tp]
            assert [e["plugin"] for e in mine if not e["timer"]] == ["on", "off", "off", "on"]
            assert [e["timer"] for e in mine].count(True) == (1 if version == "v035" else 0)
            assert {e["config"] for e in mine} == {l1_id(version, tp)}
    assert len({e["label"] for e in engines}) == len(engines) == 18


def test_sampler_alternates_after_the_warmup(checks):
    assert [checks.sampler_on(t, 1) for t in range(9)] == [False, True, False, True, False, True, False, True, False]
    assert sum(checks.sampler_on(t, 1) for t in range(1, 9)) == 4


def test_timer_generations(checks):
    def rec(i, ctx, ms, dummy=False):
        return {"iteration_index": i, "num_ctx_tokens": ctx, "num_generation_tokens": 0 if ctx else 1,
                "elapsed_ms": ms, "is_dummy": dummy}

    records = [rec(0, 0, 9.0), rec(4, 0, 2.0), rec(1, 128, 5.0), rec(2, 0, 2.0), rec(3, 0, None),
               rec(5, 0, 0.1, dummy=True), rec(6, 16, 5.0), rec(7, 0, 3.0)]
    assert checks.timer_generations(records) == [{"iterations": 4, "decode_ms": [2.0, 2.0]},
                                                 {"iterations": 2, "decode_ms": [3.0]}]


def test_rank0_entry_to_end(checks):
    ranks = [{"rank": 1, "steps": [[0, 1, 2, None, 1]]},
             {"rank": 0, "steps": [[0.0, 0.1, 5.0, 5.2, 3], [6.0, 6.1, 8.0, 8.3, 1], [9.0, 9.1, 11.0, None, 1]]}]
    assert checks.rank0_entry_to_end(ranks) == pytest.approx([2.3])


# --------------------------------------------------------------------------- the check engines on the fakes


def small_l1_plan(tmp_path: Path) -> Path:
    plan = json.loads(L1_PLAN.read_text())
    plan.update(idle_seconds=0.01, phase_min_seconds=0.01, warmup_trials=1)
    plan["probe"] = {**plan["probe"], "span_generations": 3}
    path = tmp_path / "l1-plan.json"
    path.write_text(json.dumps(plan))
    return path


def with_timer(mods: dict) -> dict:
    """The fake 0.35.0 engine with vLLM's iteration timer: one record per sampled step, delivered one step late.
    The empty batches at the end of a generation are not timed, as the timer finishes in sample_tokens."""
    base = mods["vllm"].LLM

    class TimedLLM(base):
        def __init__(self, *args, **settings):
            super().__init__(*args, **settings)
            self.timed = settings.get("enable_logging_iteration_details") is True and \
                settings.get("disable_log_stats") is False
            self.llm_engine.output_processor = types.SimpleNamespace(update_scheduler_stats=lambda stats: None)
            self.index, self.pending = 0, []

        def generate(self, prompts, params, use_tqdm=False):
            for k in range(params.max_tokens):
                self.core.step()
                start = fakes.Clock.gpu_ms
                self.worker.execute_model(fakes.scheduled(len(prompts) if k else 16 * len(prompts), prefill=k == 0))
                self.worker.sample_tokens()
                record = types.SimpleNamespace(iteration_index=self.index, num_ctx_tokens=0 if k else 128,
                                               num_generation_tokens=1 if k else 0, is_dummy=False,
                                               elapsed_ms=fakes.Clock.gpu_ms - start)
                self.index += 1
                if self.timed:
                    stats = types.SimpleNamespace(iteration_records=self.pending)
                    self.llm_engine.output_processor.update_scheduler_stats(stats)
                    self.pending = [record]
            for _ in range(fakes.EMPTY_STEPS):
                self.core.step()
                self.worker.execute_model(fakes.scheduled(0))
            n = params.max_tokens
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[1] * n)]) for _ in prompts]

    mods["vllm"].LLM = TimedLLM
    return mods


@pytest.fixture
def engine(monkeypatch, tmp_path):
    """Run one check engine in-process; returns a function of (version, plugin, timer) giving its outputs."""

    def run(version: str, plugin: str, timer: bool = False, tp: int = 1) -> tuple[dict, list, list]:
        for name in [n for n in sys.modules if n == "tp_decode_probe" or n.startswith("tp_decode_probe.")]:
            monkeypatch.delitem(sys.modules, name)
        monkeypatch.syspath_prepend(str(FOLLOW / "probe"))
        torch = fakes.fake_torch()
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "pynvml", fakes.fake_pynvml(count=2))
        fakes.Clock.gpu_ms = 0.0
        checks = _load("tp_followup_l1_checks_run", FOLLOW / "l1_checks.py")
        probe = importlib.import_module("tp_decode_probe")
        if version == "v035":
            runtime = importlib.import_module("tp_decode_probe.runtime")
            monkeypatch.setattr(runtime.multiprocessing, "parent_process", lambda: object())

        def register():  # as vLLM loads general plugins: all of them, or only those VLLM_PLUGINS names
            allowed = os.environ.get("VLLM_PLUGINS")
            if allowed is None or "tp_decode_probe" in allowed.split(","):
                probe.register()

        record = {}
        mods = (fakes.fake_vllm_064(torch, register, record) if version == "v064"
                else with_timer(fakes.fake_vllm_035(torch, register, record)))
        for name, mod in mods.items():
            monkeypatch.setitem(sys.modules, name, mod)
        samplers = []

        class FakeSampler:
            def __init__(self, path, interval):
                samplers.append(path)

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

        monkeypatch.setattr(checks, "start_trial_sampler", FakeSampler)
        for key in ("VLLM_PLUGINS", checks.measure.PROBE_ENV):
            monkeypatch.delenv(key, raising=False)
        if plugin == "off":
            monkeypatch.setenv("VLLM_PLUGINS", "")  # the parent's child environment
        out = tmp_path / f"out-{version}-{plugin}-{timer}"
        label = f"{version}-tp{tp}-x-plugin-{plugin}" + ("-timer" if timer else "")
        argv = ["--engine", "--plan", str(small_l1_plan(tmp_path)), "--out", str(out), "--label", label,
                "--config", l1_id(version, tp), "--plugin", plugin] + (["--timer"] if timer else [])
        assert checks.main(argv) == 0
        details = json.loads((out / f".l1-engine-{label}.json").read_text())
        details["settings"], details["samplers"] = record.get("settings"), samplers
        return details, read_jsonl(out / checks.TRIALS_FILE), read_jsonl(out / checks.SPANS_FILE)

    return run


def test_plugin_on_064_engine(engine):
    details, trials, spans = engine("v064", "on")
    assert "error" not in details, details.get("error")
    assert details["probe_problems"] == [] and details["probe_active_in_front_end"] is True
    assert [t["trial"] for t in trials] == list(range(9)) and all(t["status"] == "ok" for t in trials)
    assert [t["sampler"] for t in trials] == [False, True, False, True, False, True, False, True, False]
    assert all(t["plugin"] == "on" and t["timer"] is False for t in trials) and len(details["samplers"]) == 4
    assert len(spans) == 3
    for line in spans:
        assert line["span_steps"] == line["worker_steps"] == [513] and line["engine_steps"] == 513
        assert "error" not in line["summary"] and "timer_ms" not in line
        assert line["rank0_entry_to_end_ms"] == pytest.approx([2.25] * 512)


def test_plugin_off_engine_loads_no_probe(engine):
    details, trials, spans = engine("v064", "off")
    assert "error" not in details, details.get("error")
    assert "probe_problems" not in details and details["probe_active_in_front_end"] is False
    assert len(trials) == 9 and all(t["plugin"] == "off" and t["status"] == "ok" for t in trials)
    assert spans == []
    assert "tp_decode_probe.runtime" not in sys.modules


def test_timer_engine_on_035(engine):
    details, trials, spans = engine("v035", "on", timer=True)
    assert "error" not in details, details.get("error")
    assert details["settings"]["enable_logging_iteration_details"] is True
    assert details["settings"]["disable_log_stats"] is False
    assert details["probe_problems"] == [] and trials == []  # the timer engine only times spans
    assert len(spans) == 3 and details["timer_records"] > 3 * 512
    for line in spans:
        assert line["span_steps"] == line["worker_steps"] == [512] and line["timer_iterations"] == 512
        assert line["timer_ms"] == pytest.approx([2.25] * 511)
        assert line["rank0_entry_to_end_ms"] == pytest.approx([2.25] * 511)


def test_plugin_on_035_engine_without_the_timer(engine):
    details, trials, spans = engine("v035", "on")
    assert "error" not in details and "enable_logging_iteration_details" not in details["settings"]
    assert len(trials) == 9 and all("request_itl_ms" not in t["phases"]["generate"] for t in trials)
    assert all("timer_ms" not in line and line["span_steps"] == [512] for line in spans)


def test_parent_runs_every_engine_in_order(checks, tmp_path, monkeypatch):
    plan_path = small_l1_plan(tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    seen = []

    def fake_child(command, env, limit_s, marker, keep=None):
        label = command[command.index("--label") + 1]
        seen.append((label, command[0], env.get("VLLM_PLUGINS"), "--timer" in command, env["CUDA_VISIBLE_DEVICES"]))
        if "tp1-2" not in label:  # one engine dies before it writes its details
            (out / f".l1-engine-{label}.json").write_text(json.dumps({"label": label, "probe_problems": []}))
        return {"exit_code": 0, "finished": "tp1-2" not in label, "kept": ["x"]}

    monkeypatch.setattr(checks.first, "_run_child", fake_child)
    monkeypatch.setattr(checks.first, "Meter", lambda indices, interval: None)
    monkeypatch.setattr(checks.first, "_wait_for_free_memory", lambda meter: [0, 0])
    assert checks.main(["--plan", str(plan_path), "--out", str(out), "--python", "v064=/py064",
                        "--python", "v035=/py035"]) == 0
    expected = checks.check_engines(json.loads(plan_path.read_text()), "L1")
    assert [s[0] for s in seen] == [e["label"] for e in expected]
    for (label, python, plugins, timer, gpus), e in zip(seen, expected):
        assert python == ("/py064" if e["version"] == "v064" else "/py035")
        assert plugins == ("" if e["plugin"] == "off" else None) and timer == e["timer"]
        assert gpus == ("0" if e["tp"] == 1 else "0,1")
    engines = json.loads((out / checks.ENGINES_FILE).read_text())
    assert [e["label"] for e in engines] == [e["label"] for e in expected]
    assert all("kept" not in e["process"] for e in engines)
    lost = [e for e in engines if "tp1-2" in e["label"]]
    assert lost and all(e["process"]["finished"] is False and "probe_problems" not in e for e in lost)
    assert not list(out.glob(".l1-engine-*"))


# --------------------------------------------------------------------------- gates on a synthetic job


def l1_truth(config: dict) -> dict:
    h, g, go = 0.8, 3.0 + 2.0 * (config["workload"] == "llama31_70b"), 0.3
    kind, ms = config["knob"]["kind"], config["knob"]["ms"]
    sleep = 1.0 if kind == "gpu_sleep" else 0.0
    if kind in ("driver_delay", "worker_delay"):
        h += ms
    gm = g - go + sleep
    itl = h + gm + go
    return {"itl": itl, "gm": gm, "go": go, "t": itl, "span": gm, "sleep_ms": 1.0 if sleep else None}


def ready_manifest(manifest: dict, plan: dict) -> dict:
    """What measure.py adds on the pod: the heartbeat records, the bandwidth probe and the collectives."""
    for engine in manifest["engines"]:
        engine["probe_registry"] = {"1": {"rank": 0}}
        engine["probe_slots"] = {"0": 1}
    manifest["bandwidth"] = {v: {"gpus": [{"device": d} for d in range(2)]} for v in ("v064", "v035")}
    manifest["collectives"] = {f"{c['workload']}:{c['tp']}": {"run": {}} for c in plan["configs"] if c["tp"] > 1}
    return manifest


def write_job(root: Path, checks, step_ms: dict | None = None) -> None:
    """A finished L1 job that passes every gate. ``step_ms`` sets the check trials' step per (plugin, sampler)."""
    plan = json.loads(L1_PLAN.read_text())
    plan["rules"]["bootstrap"] = 200
    (root / "l1-plan.json").write_text(json.dumps(plan))
    shutil.copy(root / "l1-plan.json", root / "plan.json")  # write_run hashes plan.json
    run_dir = synthetic.write_run(root, plan, "L1", 1, l1_truth, name=JOB)
    (root / "l1-runs").mkdir()
    run_dir = run_dir.rename(root / "l1-runs" / JOB)
    manifest = ready_manifest(json.loads((run_dir / "manifest.json").read_text()), plan)
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    engines, trials, spans = [], [], []
    for e in checks.check_engines(plan, "L1"):
        config = next(c for c in plan["configs"] if c["id"] == e["config"])
        engines.append({**e, "process": {"finished": True, "exit_code": 0},
                        "probe_active_in_front_end": e["plugin"] == "on",
                        **({"probe_problems": []} if e["plugin"] == "on" else {})})
        steps = 513 if e["version"] == "v064" else 512
        if not e["timer"]:
            for t in range(9):
                sampler = checks.sampler_on(t, 1)
                ms = (step_ms or {}).get((e["plugin"], sampler), 5.0)
                trials.append({**synthetic.trial_record(config, t, t == 0, ms), "engine": e["label"],
                               "plugin": e["plugin"], "timer": False, "sampler": sampler})
        if e["plugin"] == "on":
            for g in range(3):
                line = {"engine": e["label"], "version": e["version"], "tp": e["tp"], "generation": g,
                        "engine_steps": steps if e["version"] == "v064" else 2 * steps,
                        "worker_steps": [steps] * e["tp"], "span_steps": [steps] * e["tp"],
                        "rank0_entry_to_end_ms": [4.0] * 511, "summary": {}}
                if e["timer"]:
                    line.update(timer_iterations=steps, timer_ms=[4.02] * 511)
                spans.append(line)
    (run_dir / checks.ENGINES_FILE).write_text(json.dumps(engines))
    for name, lines in ((checks.TRIALS_FILE, trials), (checks.SPANS_FILE, spans)):
        (run_dir / name).write_text("".join(json.dumps(x) + "\n" for x in lines))
    pod = {"outcome": "finished", "deleted": True, "self_delete": {"worked": True},
           "fetched": {"run_files": ["manifest.json", "trials.jsonl", "spans.jsonl", "profiles.jsonl"],
                       "traces": "copied"},
           "pod_side": {"environments": {v: {"packages": 200, "probe": "0.1.0"} for v in ("v064", "v035")}}}
    (root / "raw" / JOB / "p1").mkdir(parents=True)
    (root / "raw" / JOB / "p0").mkdir(parents=True)
    (root / "raw" / JOB / "p0" / "pod.json").write_text(json.dumps({"outcome": "wrong host"}))
    (root / "raw" / JOB / "p1" / "pod.json").write_text(json.dumps(pod))


def results(gates, root: Path) -> dict:
    return {name: ok for name, ok, _detail in gates.gates(root, JOB)}


def edit_jsonl(path: Path, change) -> None:
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    path.write_text("".join(json.dumps(change(x)) + "\n" for x in lines))


def test_a_good_job_passes_every_gate(gates, checks, tmp_path, capsys):
    write_job(tmp_path, checks)
    assert gates.main([JOB, "--data", str(tmp_path)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 12 and all(line.startswith("pass: ") for line in printed)
    assert not any(ch.isdigit() for line in printed for ch in line.replace("0.6.4", "").replace("0.35.0", "")
                   .replace("1%", "").replace("rank-0", ""))  # only pass or fail, no measurement
    saved = json.loads((tmp_path / "raw" / JOB / "l1-gates.json").read_text())
    assert [g["pass"] for g in saved] == [True] * 12


@pytest.mark.parametrize("breakage, gate", [
    ("probe_off_active", "every expected process has a heartbeat on each version"),
    ("engine_lost", "every expected process has a heartbeat on each version"),
    ("probe_problem", "every expected process has a heartbeat on each version"),
    ("no_registry", "every expected process has a heartbeat on each version"),
    ("span_short", "span counts match the engine's step count"),
    ("engine_steps", "span counts match the engine's step count"),
    ("timer_iterations", "span counts match the engine's step count"),
    ("probe_errors", "span counts match the engine's step count"),
    ("timer_far", "the plugin's rank-0 span agrees with vLLM 0.35.0's iteration timer"),
    ("plugin_slow", "the plugin on or off changes the step by less than 1%"),
    ("sampler_slow", "the sampler on or off changes the step by less than 1%"),
    ("no_self_delete", "the probe, copy-back and self-deletion work"),
    ("env_missing", "both environments build"),
    ("recovery", "the recovery rule and level check pass on 0.6.4"),
    ("profile", "profiles summarize on the machine"),
    ("t_70b", "the T gate passes"),
    ("bandwidth_error", "the bandwidth probe and collectives benchmark run"),
    ("bandwidth_short", "the bandwidth probe and collectives benchmark run"),
    ("collectives_missing", "the bandwidth probe and collectives benchmark run"),
])
def test_each_breakage_fails_its_gate(gates, checks, tmp_path, breakage, gate):
    step_ms = {("on", True): 5.06, ("on", False): 5.06} if breakage == "plugin_slow" else \
        {("on", True): 5.06, ("off", True): 5.06} if breakage == "sampler_slow" else None
    write_job(tmp_path, checks, step_ms)
    run_dir, pod_path = tmp_path / "l1-runs" / JOB, tmp_path / "raw" / JOB / "p1" / "pod.json"
    engines_path = run_dir / checks.ENGINES_FILE
    engines = json.loads(engines_path.read_text())
    pod = json.loads(pod_path.read_text())
    if breakage == "probe_off_active":
        next(e for e in engines if e["plugin"] == "off")["probe_active_in_front_end"] = True
    if breakage == "engine_lost":
        engines[3]["process"]["finished"] = False
    if breakage == "probe_problem":
        engines[0]["probe_problems"] = ["rank 1: no heartbeat"]
    if breakage == "span_short":
        edit_jsonl(run_dir / checks.SPANS_FILE, lambda x: {**x, "span_steps": [x["span_steps"][0] - 1]
                                                          + x["span_steps"][1:]} if x["generation"] == 1 else x)
    if breakage == "engine_steps":
        edit_jsonl(run_dir / checks.SPANS_FILE, lambda x: {**x, "engine_steps": 512} if x["version"] == "v064" else x)
    if breakage == "timer_iterations":
        edit_jsonl(run_dir / checks.SPANS_FILE, lambda x: {**x, "timer_iterations": 511} if "timer_ms" in x else x)
    if breakage == "probe_errors":
        edit_jsonl(run_dir / checks.SPANS_FILE, lambda x: {**x, "probe_errors": 3} if x["generation"] == 2 else x)
    if breakage == "timer_far":
        edit_jsonl(run_dir / checks.SPANS_FILE, lambda x: {**x, "timer_ms": [3.9] * 511} if "timer_ms" in x else x)
    if breakage == "no_self_delete":
        pod["self_delete"] = {"worked": False}
    if breakage == "env_missing":
        pod["pod_side"]["environments"].pop("v035")
    plan = json.loads((tmp_path / "l1-plan.json").read_text())
    if breakage in ("recovery", "profile", "t_70b"):
        # Rebuild the measured run with a broken control, a failed profile or a T far from ITL on a 0.35.0
        # 70B cell, then rehash its manifest.
        tweaks = {"recovery": {"l1-v064-llama31-8b-tp2-b1-128x512-wrk1p0": {"itl": lambda v: v["itl"] - 0.5}},
                  "t_70b": {"l1-v035-llama31-70b-tp2-b1-200x200-base": {"t": lambda v: v["itl"] * 1.02}}}
        truth = synthetic.tweak(l1_truth, **tweaks[breakage]) if breakage in tweaks else l1_truth
        shutil.rmtree(run_dir.parent / "redo", ignore_errors=True)
        redo = synthetic.write_run(tmp_path, plan, "L1", 1, truth, name="redo")
        if breakage == "profile":
            profiles = [json.loads(x) for x in (redo / "profiles.jsonl").read_text().splitlines()]
            i = next(i for i, x in enumerate(profiles) if "-v035-" in x["config_id"])  # 0.6.4's feed the level check
            profiles[i] = {"config_id": profiles[i]["config_id"], "error": "trace was empty"}
            data = "".join(json.dumps(x, sort_keys=True) + "\n" for x in profiles).encode()
            (redo / "profiles.jsonl").write_bytes(data)
            manifest = json.loads((redo / "manifest.json").read_text())
            manifest["files_sha256"]["profiles.jsonl"] = synthetic.protocol.sha256_bytes(data)
            manifest["files_bytes"]["profiles.jsonl"] = len(data)
            (redo / "manifest.json").write_text(json.dumps(manifest))
        for name in ("manifest.json", "trials.jsonl", "spans.jsonl", "profiles.jsonl"):
            shutil.copy(redo / name, run_dir / name)
        manifest = ready_manifest(json.loads((run_dir / "manifest.json").read_text()), plan)
        (run_dir / "manifest.json").write_text(json.dumps(manifest))
    if breakage in ("no_registry", "bandwidth_error", "bandwidth_short", "collectives_missing"):
        manifest = json.loads((run_dir / "manifest.json").read_text())
        if breakage == "no_registry":
            manifest["engines"][-1].pop("probe_registry")
        if breakage == "bandwidth_error":
            manifest["bandwidth"]["v035"] = {"error": "CUDA error: out of memory"}
        if breakage == "bandwidth_short":
            manifest["bandwidth"]["v064"]["gpus"].pop()
        if breakage == "collectives_missing":
            manifest["collectives"].pop("llama31_70b:2")
        (run_dir / "manifest.json").write_text(json.dumps(manifest))
    engines_path.write_text(json.dumps(engines))
    pod_path.write_text(json.dumps(pod))
    outcome = results(gates, tmp_path)
    assert outcome[gate] is False
    # without a profile there is no idle share for the launch call either
    also = ["the launch call is timed in every configuration"] if breakage == "profile" else []
    assert [name for name, ok in outcome.items() if not ok] == [gate, *also]


def test_a_job_whose_files_do_not_load(gates, checks, tmp_path):
    write_job(tmp_path, checks)
    (tmp_path / "l1-runs" / JOB / "trials.jsonl").write_text("{}\n")
    outcome = results(gates, tmp_path)
    assert outcome == {"both environments build": True, "the run's files load": False}


def test_a_failed_pod_is_gated_from_its_partial_copy(gates, checks, tmp_path, capsys):
    # l1_checks.py failed after measure.py finished: the launcher copied the run to the pod's partial folder.
    write_job(tmp_path, checks)
    pod_dir = tmp_path / "raw" / JOB / "p1"
    (tmp_path / "l1-runs" / JOB).rename(pod_dir / "partial")
    pod = json.loads((pod_dir / "pod.json").read_text())
    pod.update(outcome="failed", self_delete=None)
    (pod_dir / "pod.json").write_text(json.dumps(pod))
    assert gates.main([JOB, "--data", str(tmp_path)]) == 1
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("note: no pod finished")
    assert [x for x in printed[1:] if x.startswith("FAIL")] == ["FAIL: the probe, copy-back and self-deletion work"]
    assert len(printed) == 13


def test_a_sampler_that_does_not_stop_is_killed(checks):
    import subprocess

    calls = []

    class Stuck:
        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout=None):
            calls.append(("wait", timeout))
            if timeout is not None:
                raise subprocess.TimeoutExpired("sampler.py", timeout)
            return -9

        def kill(self):
            calls.append("kill")

    checks.stop_sampler(Stuck())
    assert calls == ["terminate", ("wait", 30), "kill", ("wait", None)]


# --------------------------------------------------------------------------- pilot gates

PILOT_JOB = "pilot-a100-T-run1"


def write_pilot(root: Path, gates, truth=None, edit=None) -> Path:
    """A finished A100 pilot that passes every pilot gate: plan.json's 8B configurations at TP 1 and 8."""
    plan = json.loads((DATA / "plan.json").read_text())
    plan["rules"]["bootstrap"] = 100
    (root / "plan.json").write_text(json.dumps(plan))
    run_dir = synthetic.write_run(root, gates.pilot_plan(plan, "A100"), "A100", 1, truth or synthetic.default_truth(),
                                  name=PILOT_JOB, edit=edit)
    (root / "pilot-runs").mkdir()
    run_dir = run_dir.rename(root / "pilot-runs" / PILOT_JOB)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    for engine in manifest["engines"]:
        engine["probe_registry"] = {"1": {"rank": 0}}
    manifest["bandwidth"] = {"v064": {"gpus": [{"device": d} for d in range(8)]}}
    manifest["collectives"] = {"llama31_8b:8": {"run": {}}}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    pod = {"outcome": "finished", "pod_type": "A100", "deleted": True, "self_delete": {"worked": True},
           "fetched": {"run_files": ["manifest.json", "trials.jsonl", "spans.jsonl", "profiles.jsonl"]},
           "pod_side": {"environments": {"v064": {"packages": 150, "probe": "0.1.0"}}}}
    (root / "raw" / PILOT_JOB / "p1").mkdir(parents=True)
    (root / "raw" / PILOT_JOB / "p1" / "pod.json").write_text(json.dumps(pod))
    return run_dir


def test_a_good_pilot_passes_every_pilot_gate(gates, tmp_path, capsys):
    write_pilot(tmp_path, gates)
    assert gates.main([PILOT_JOB, "--data", str(tmp_path), "--stage", "pilot"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed == ["pass: the environments build", "pass: every expected process has a heartbeat on each version",
                       "pass: the recovery rule and level check pass on 0.6.4", "pass: the T gate passes",
                       "pass: profiles summarize on the machine",
                       "pass: the launch call is timed in every configuration",
                       "pass: the bandwidth probe and collectives benchmark run",
                       "pass: the copy-back and self-deletion work"]
    saved = json.loads((tmp_path / "raw" / PILOT_JOB / "pilot-gates.json").read_text())
    assert len(saved) == 8 and not (tmp_path / "raw" / PILOT_JOB / "l1-gates.json").exists()


@pytest.mark.parametrize("breakage, gate", [
    ("recovery", "the recovery rule and level check pass on 0.6.4"),
    ("t_gate", "the T gate passes"),
    ("trials", "the T gate passes"),
    ("collectives", "the bandwidth probe and collectives benchmark run"),
    ("environment", "the environments build"),
])
def test_each_pilot_breakage_fails_its_gate(gates, tmp_path, breakage, gate):
    truth = synthetic.default_truth()
    if breakage == "recovery":  # the 1.0 ms driver delay at TP 8 comes back as 0.5 ms
        truth = synthetic.tweak(truth, **{"a100-v064-llama31-8b-tp8-b1-128x512-drv1p0": {
            "itl": lambda v: v["itl"] - 0.5, "t": lambda v: v["t"] - 0.5}})
    if breakage == "t_gate":
        truth = synthetic.tweak(truth, **{"a100-v064-llama31-8b-tp1-b64-128x512-base": {
            "t": lambda v: v["itl"] * 1.02}})
    lost = "a100-v064-llama31-8b-tp1-b64-128x512-base"

    def edit(records, spans, profiles, details):
        for r in records if breakage == "trials" else ():
            if r["config_id"] == lost:
                r.update(status="failed", error="boom")

    run_dir = write_pilot(tmp_path, gates, truth, edit)
    if breakage == "collectives":
        manifest = json.loads((run_dir / "manifest.json").read_text())
        manifest["collectives"] = {}
        (run_dir / "manifest.json").write_text(json.dumps(manifest))
    if breakage == "environment":
        path = tmp_path / "raw" / PILOT_JOB / "p1" / "pod.json"
        pod = json.loads(path.read_text())
        pod["pod_side"]["environments"]["v064"]["probe"] = None
        path.write_text(json.dumps(pod))
    outcome = {name: ok for name, ok, _detail in gates.gates(tmp_path, PILOT_JOB, "pilot")}
    assert [name for name, ok in outcome.items() if not ok] == [gate]


@pytest.mark.parametrize("change", [{"launch_ms": None}, {"launch_ms": 50.0}])
def test_a_missing_or_impossible_launch_time_fails_its_gate(gates, tmp_path, change):
    def edit(records, spans, profiles, details):
        next(s for s in spans if s["config_id"].endswith("tp8-b1-128x512-again")).update(change)

    write_pilot(tmp_path, gates, synthetic.default_truth(), edit)
    outcome = {name: ok for name, ok, _detail in gates.gates(tmp_path, PILOT_JOB, "pilot")}
    assert [name for name, ok in outcome.items() if not ok] == ["the launch call is timed in every configuration"]


def test_records_lists_pods_and_gates_without_addresses_or_balances(tmp_path, capsys):
    records = _load("tp_followup_records", FOLLOW / "records.py")
    assert records.main(["--data", str(tmp_path)]) == 1 and not (tmp_path / "pods.csv").exists()
    for job, pod, outcome, created in (("pilot-x", "p2", "finished", "2026-12-16T02:00:00Z"),
                                       ("pilot-x", "p1", "wrong host", "2026-12-16T01:00:00Z")):
        folder = tmp_path / "raw" / job / pod
        folder.mkdir(parents=True)
        (folder / "pod.json").write_text(json.dumps({
            "id": f"id-{pod}", "provider": "runpod", "place": "US-MO-1", "stage": "pilot", "pod_type": "A100", "run": 1,
            "outcome": outcome, "created_utc": created, "deleted_utc": "2026-12-16T02:30:00Z",
            "balance_before": 123.45, "host": "203.0.113.9", "pod_side": {"host_check": {"cpu_model": "EPYC 7742"}}}))
    (tmp_path / "raw" / "pilot-x" / "pilot-gates.json").write_text(json.dumps([{"gate": "g", "pass": False}]))
    (tmp_path / "ledger-billed.json").write_text(json.dumps({"runpod:id-p1": {"usd": 0.777}}))
    assert records.main(["--data", str(tmp_path)]) == 0
    pods = (tmp_path / "pods.csv").read_text()
    assert pods.splitlines()[1].endswith("EPYC 7742,wrong host,2026-12-16T01:00:00Z,2026-12-16T02:30:00Z,90,0.78")
    assert "203.0.113.9" not in pods and "123.45" not in pods
    assert (tmp_path / "gates.csv").read_text().splitlines() == ["job,gate,pass", "pilot-x,g,False"]


def test_a_profile_without_its_times_fails_the_profile_gate(gates):
    plan = {"configs": [{"id": "a", "profile": True}, {"id": "b", "profile": True}, {"id": "c", "profile": False}]}
    good = [{"config_id": c, "summary": {"outside_ms": 0.3}} for c in ("a", "b", "extra")]
    assert gates.gate_profiles(plan, good)[0]
    for summary in ({"error": "fewer than two graph steps"}, {}, None):
        assert gates.gate_profiles(plan, [good[0], {"config_id": "b", "summary": summary}]) == (
            False, {"missing_or_failed": ["b"]})


def test_the_pilot_slice_is_the_launchers(gates):
    launch = _load("tp_followup_launch_for_pilot", FOLLOW / "launch.py")
    plan = json.loads((DATA / "plan.json").read_text())
    for pod_type in plan["pod_types"]:
        assert [c["id"] for c in gates.pilot_plan(plan, pod_type)["configs"]] == launch.stage_configs(
            plan, pod_type, "pilot")
