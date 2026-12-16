#!/usr/bin/env python3
"""Print the L1 or pilot gates of the follow-up TP decode test as pass or FAIL (README, Stages).

    python paper/scripts/tp_followup/l1_gates.py JOB [--data paper/data/gpu-tp-followup]
    python paper/scripts/tp_followup/l1_gates.py JOB --stage pilot
    python paper/scripts/tp_followup/l1_gates.py JOB --stage run     (or --stage other)

JOB is a job name. An L1 run folder is l1-runs/JOB (measure.py's and l1_checks.py's
files), a pilot's is pilot-runs/JOB, and the pod records are under raw/JOB. One line
per gate is printed, and no measurement. The values behind each gate go to
raw/JOB/l1-gates.json (pilot-gates.json for a pilot), for the fix after a failed gate.
When no pod finished, the gates read the last failed pod's partial copy
(raw/JOB/pN/partial), so each gate still says what broke, and the last gate fails.

A pilot runs plan.json's 8B configurations at TP 1 and 8 on one pod type, without
l1_checks.py, so it has the gates that need no check engines: environments,
heartbeats, the recovery rule and level check at TP 1 and 8, the T gate, profiles,
the bandwidth probe and collectives, and the copy-back. L1 and pilot measurements never
enter the results.

For a declared run (runs/JOB) and a run on another machine (other-runs/JOB) it prints only
which of the README's checks failed and whether the run is repeated.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
import l1_checks  # noqa: E402

first = analyze.first
DATA = analyze.DATA
OVERHEAD_LIMIT = 0.01  # plugin and sampler: less than 1% of the step
TIMER_LIMIT = 0.01  # the plugin's rank-0 span and vLLM 0.35.0's timer: within 1%
L1_DEGREES = (1, 2)
PILOT_DEGREES = (1, 8)  # the pilot's 8B degrees, as launch.py chooses them
STAGES = {"l1": ("l1-plan.json", "l1-runs", "l1-gates.json"), "pilot": ("plan.json", "pilot-runs", "pilot-gates.json"),
          "run": ("plan.json", "runs", "run-gates.json"), "other": ("plan.json", "other-runs", "other-gates.json")}
CHECKED = ("run", "other")  # the stages whose runs get the README's checks, and no result printed


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def finished_pod(raw: Path) -> dict | None:
    """The record of the job's pod whose run finished, with its pod-side record."""
    for path in sorted(raw.glob("p*/pod.json"), key=_pod_number):
        record = json.loads(path.read_text())
        if record.get("outcome") == "finished":
            return record
    return None


def _pod_number(path: Path) -> int:
    return int(path.parent.name[1:]) if path.parent.name[1:].isdigit() else -1


def job_files(data: Path, job: str, folder: str = "l1-runs") -> tuple[dict | None, Path, bool]:
    """The finished pod's record and the run folder, else the last failed pod's record and partial copy."""
    raw, run_dir = data / "raw" / job, data / folder / job
    pod = finished_pod(raw)
    if pod is not None or run_dir.exists():
        return pod, run_dir, False
    for path in sorted(raw.glob("p*/pod.json"), key=_pod_number, reverse=True):
        if (path.parent / "partial" / "manifest.json").exists():
            return json.loads(path.read_text()), path.parent / "partial", True
    return None, run_dir, False


def pilot_plan(plan: dict, pod_type: str) -> dict:
    """The part of plan.json one pilot measures: its pod type's 8B configurations at TP 1 and 8."""
    return {**plan, "pod_types": {pod_type: plan["pod_types"][pod_type]},
            "configs": [c for c in plan["configs"] if c["pod_type"] == pod_type and c["workload"] == "llama31_8b"
                        and c["tp"] in PILOT_DEGREES]}


def gate_environments(pod: dict | None, versions: tuple[str, ...] = ("v064", "v035")) -> tuple[bool, dict]:
    side = (pod or {}).get("pod_side") or {}
    envs = side.get("environments") or {} if isinstance(side, dict) else {}
    detail = {v: {k: envs.get(v, {}).get(k) for k in ("packages", "probe")} for v in versions}
    return all(envs.get(v, {}).get("probe") for v in versions), detail


def gate_heartbeats(plan: dict, manifest: dict, engines: list[dict], expected: list[str] | None = None
                    ) -> tuple[bool, dict]:
    """Every engine of measure.py and of l1_checks.py ran, and each one with the plugin has every heartbeat."""
    measured = manifest.get("engines", [])
    reached = {cid for e in measured for cid in e.get("configs", [])}
    unmeasured = sorted(c["id"] for c in plan["configs"] if c["id"] not in reached)
    failed = [e.get("label") or ",".join(e.get("configs", [])) for e in measured + engines if e.get("error")]
    failed += [e["label"] for e in engines if not (e.get("process") or {}).get("finished")]
    problems = [e["probe_problems"] for e in measured + engines if e.get("probe_problems")]
    # measure.py records the registry and slots only after the heartbeat check passed.
    unchecked = [",".join(e.get("configs", [])) for e in measured if not e.get("probe_registry")]
    unchecked += [e["label"] for e in engines if e.get("plugin") == "on" and "probe_problems" not in e]
    active_when_off = [e["label"] for e in engines if e.get("plugin") == "off" and e.get("probe_active_in_front_end")]
    labels = [e.get("label") for e in engines]
    if expected is None:
        expected = [e["label"] for e in l1_checks.check_engines(plan, next(iter(plan["pod_types"])))]
    ok = not (unmeasured or failed or problems or unchecked or active_when_off) and labels == expected
    return ok, {"configs_not_measured": unmeasured, "engines_failed": failed, "probe_problems": problems,
                "plugin_engines_without_heartbeat_check": unchecked, "probe_active_with_plugins_off": active_when_off,
                "check_engines": labels}


def gate_span_counts(lines: list[dict]) -> tuple[bool, dict]:
    """Every rank's spans match its own step counter, and the step count matches the engine's own count.

    On 0.6.4 the engine's own count is ``LLMEngine.step``, which includes the extra
    asynchronous step per generation. On 0.35.0 the batch queue can call the engine-core
    step more than once per model step, so the engine's own count there is the number of
    iterations vLLM's iteration timer reports for the generation.
    """
    problems, counts = [], {}
    for x in lines:
        where = f"{x['engine']} generation {x['generation']}"
        spans, workers = x["span_steps"], x["worker_steps"]
        if x.get("probe_errors") or x.get("probe_overflow"):
            problems.append(f"{where}: the probe counted {x.get('probe_errors')} errors and "
                            f"{x.get('probe_overflow')} ring overflows")
        if not spans or len(spans) != x["tp"] or spans != workers or len(set(spans)) != 1 or spans[0] <= 0:
            problems.append(f"{where}: spans {spans}, step counters {workers}")
            continue
        counts.setdefault((x["version"], x["tp"]), set()).add(spans[0])
        if x["version"] == "v064" and x.get("engine_steps") != spans[0]:
            problems.append(f"{where}: {spans[0]} steps, LLMEngine.step ran {x.get('engine_steps')} times")
        if x["version"] == "v035" and "timer_iterations" in x and x["timer_iterations"] != spans[0]:
            problems.append(f"{where}: {spans[0]} steps, vLLM timed {x['timer_iterations']} iterations")
    for (version, tp), values in sorted(counts.items()):
        if len(values) != 1:
            problems.append(f"{version} TP {tp}: step counts differ between generations {sorted(values)}")
    timed = {x["tp"] for x in lines if x["version"] == "v035" and "timer_iterations" in x}
    if not lines or {v for v, _ in counts} != {"v064", "v035"} or timed != {x["tp"] for x in lines}:
        problems.append("a version has no span generations, or a degree has no timed 0.35.0 engine")
    return not problems, {"problems": problems, "steps": {f"{v} TP {t}": sorted(n) for (v, t), n in counts.items()}}


def gate_recovery_and_level(plan: dict, cells: dict, degrees: tuple[int, int] = L1_DEGREES) -> tuple[bool, dict]:
    result = analyze.recovery(plan, cells, "v064", degrees)
    levels = {cid: c.get("level_ratio") for cid, c in cells.items()
              if c["config"]["version"] == "v064" and c["config"]["profile"]}
    level_ok = bool(levels) and all(cells[cid]["level"] for cid in levels)
    return bool(result["pass"]) and level_ok, {"recovery": [{k: r.get(k) for k in (
        "tp", "control", "required", "recovered", "delta_h_ms", "delta_g_ms", "problems")} for r in result["rows"]],
        "level_ratio": levels}


def gate_t(cells: dict) -> tuple[bool, dict]:
    """Every configuration without a knob, whose H is reported. The knob controls enter the recovery rule."""
    ratios = {cid: c.get("t_ratio") for cid, c in cells.items() if c["config"]["knob"]["kind"] == "none"}
    # T is compared with the span run's own client time, so lost trials must be asked for by name.
    missing = sorted(cid for cid, c in cells.items() if c["itl"] is None or c["t"] is None
                     or (cid in ratios and c["g"] is not None and c["h"] is None))
    return bool(ratios) and not missing and all(cells[cid]["t_gate"] is True for cid in ratios), {
        "missing_trials_spans_or_h": missing, "t_over_client": ratios, "t_over_itl": {cid: cells[cid].get("t_over_itl") for cid in ratios}}


def gate_machine(plan: dict, manifest: dict) -> tuple[bool, dict]:
    """The bandwidth probe ran on every GPU in each environment, and the collectives benchmark at each degree."""
    pod_type = next(iter(plan["pod_types"]))
    gpus = plan["devices"][plan["pod_types"][pod_type]["device"]]["gpus"]
    bandwidth = manifest.get("bandwidth") or {}
    probe = {v: "error" if "error" in (bandwidth.get(v) or {"error": 1}) else len(bandwidth[v].get("gpus") or [])
             for v in plan["pod_types"][pod_type]["versions"]}
    wanted = {f"{c['workload']}:{c['tp']}" for c in plan["configs"] if c["tp"] > 1}
    collectives = manifest.get("collectives") or {}
    found = {key: "error" if "error" in (collectives.get(key) or {"error": 1}) else "ran" for key in sorted(wanted)}
    ok = bool(probe) and all(n == gpus for n in probe.values()) and all(v == "ran" for v in found.values())
    return ok, {"bandwidth_gpus": probe, "collectives": found}


def gate_timer(lines: list[dict], output_tokens: int) -> tuple[bool, dict]:
    ratios = []
    for x in lines:
        if "timer_ms" not in x:
            continue
        if not x["rank0_entry_to_end_ms"] or not x["timer_ms"]:
            ratios.append(None)
            continue
        ours, theirs = x["rank0_entry_to_end_ms"], x["timer_ms"]
        enough = min(len(ours), len(theirs)) >= output_tokens - 2
        ratios.append(statistics.fmean(ours) / statistics.fmean(theirs) if enough else None)
    ok = bool(ratios) and all(r is not None and abs(r - 1) <= TIMER_LIMIT for r in ratios)
    return ok, {"plugin_over_timer": ratios}


def _steps(records: list[dict], config: dict, **match) -> list[float]:
    out = []
    for r in records:
        if r["warmup"] or r["status"] != "ok" or r.get("timer") or any(r.get(k) != v for k, v in match.items()):
            continue
        try:
            out.append(first.trial_decode(r, config)["step_ms"])
        except ValueError:
            pass
    return out


def gate_overhead(plan: dict, records: list[dict], field: str, on, off) -> tuple[bool, dict]:
    """Mean step with the plugin (or sampler) on over the mean with it off, per version and degree."""
    ratios = {}
    for config_id in sorted({r["config_id"] for r in records}):
        config = next(c for c in plan["configs"] if c["id"] == config_id)
        mine = [r for r in records if r["config_id"] == config_id]
        a, b = _steps(mine, config, **{field: on}), _steps(mine, config, **{field: off})
        ratios[config_id] = statistics.fmean(a) / statistics.fmean(b) if len(a) >= 4 and len(b) >= 4 else None
    ok = len(ratios) == 4 and all(r is not None and abs(r - 1) < OVERHEAD_LIMIT for r in ratios.values())
    return ok, {"on_over_off": ratios}


def gate_profiles(plan: dict, profiles: list[dict]) -> tuple[bool, dict]:
    wanted = {c["id"] for c in plan["configs"] if c["profile"]}
    good = {p["config_id"] for p in profiles
            if not p.get("error") and (p.get("summary") or {}).get("outside_ms") is not None}
    return bool(wanted) and wanted <= good, {"missing_or_failed": sorted(wanted - good)}


def gate_launch(cells: dict) -> tuple[bool, dict]:
    """Every configuration has the host time in the graph launch call, and its part with the GPU idle."""
    missing = sorted(cid for cid, c in cells.items() if c["launch"] is None or c["w"] is None)
    # The GPU waits for the call inside the span X - L, so the wait can never be the longer one.
    impossible = sorted(cid for cid, c in cells.items() if c["w"] is not None and not 0 <= c["w"] < c["gm"])
    return bool(cells) and not missing and not impossible, {"missing": missing, "impossible": impossible}


def gate_path(pod: dict | None) -> tuple[bool, dict]:
    pod = pod or {}
    fetched = pod.get("fetched") or {}
    detail = {"outcome": pod.get("outcome"), "run_files": fetched.get("run_files"), "traces": fetched.get("traces"),
              "self_delete": (pod.get("self_delete") or {}).get("worked"), "deleted": pod.get("deleted")}
    ok = (pod.get("outcome") == "finished" and "manifest.json" in (fetched.get("run_files") or [])
          and bool(detail["self_delete"]) and bool(pod.get("deleted")))
    return ok, detail


def gates(data: Path, job: str, stage: str = "l1") -> list[tuple[str, bool, dict]]:
    plan_name, folder, _ = STAGES[stage]
    plan_path = data / plan_name
    plan = json.loads(plan_path.read_text())
    pod, run_dir, _partial = job_files(data, job, folder)
    run, problems, _notes = analyze.load_run(run_dir, plan, analyze.protocol.sha256_file(plan_path))
    if stage in CHECKED:  # the README's repeat rule: which checks failed, and no result
        if run is not None:
            with (data / "predictions.csv").open() as handle:
                predictions = {r["id"]: r for r in csv.DictReader(handle)}
            problems = analyze.run_problems(plan, analyze.collect(plan, [run])[(run["pod_type"], run["run"])],
                                            predictions)
        return [("the run's checks", not problems, {"failed": problems})]
    if stage == "pilot":
        pod_type = (pod or {}).get("pod_type") or (run or {}).get("pod_type")
        if pod_type not in plan["pod_types"]:
            return [("the pod's type is known", False, {"pod_type": pod_type, "problems": problems})]
        plan = pilot_plan(plan, pod_type)
        out = [("the environments build", *gate_environments(pod, tuple(plan["pod_types"][pod_type]["versions"])))]
    else:
        out = [("both environments build", *gate_environments(pod))]
    if run is None:
        return out + [("the run's files load", False, {"problems": problems})]
    cells = analyze.collect(plan, [run])[(run["pod_type"], run["run"])]
    if stage == "pilot":
        return out + [
            ("every expected process has a heartbeat on each version",
             *gate_heartbeats(plan, run["manifest"], [], expected=[])),
            ("the recovery rule and level check pass on 0.6.4", *gate_recovery_and_level(plan, cells, PILOT_DEGREES)),
            ("the T gate passes", *gate_t(cells)),
            ("profiles summarize on the machine", *gate_profiles(plan, run["profiles"])),
            ("the launch call is timed in every configuration", *gate_launch(cells)),
            ("the bandwidth probe and collectives benchmark run", *gate_machine(plan, run["manifest"])),
            ("the copy-back and self-deletion work", *gate_path(pod)),
        ]
    engines = json.loads((run_dir / "l1-engines.json").read_text()) if (run_dir / "l1-engines.json").exists() else []
    lines, records = _jsonl(run_dir / "l1-spans.jsonl"), _jsonl(run_dir / "l1-checks.jsonl")
    output_tokens = next(c["output_tokens"] for c in plan["configs"] if c["block"] == "host")
    out += [
        ("every expected process has a heartbeat on each version", *gate_heartbeats(plan, run["manifest"], engines)),
        ("span counts match the engine's step count", *gate_span_counts(lines)),
        ("the recovery rule and level check pass on 0.6.4", *gate_recovery_and_level(plan, cells)),
        ("the T gate passes", *gate_t(cells)),
        ("the plugin's rank-0 span agrees with vLLM 0.35.0's iteration timer", *gate_timer(lines, output_tokens)),
        ("the plugin on or off changes the step by less than 1%", *gate_overhead(plan, records, "plugin", "on", "off")),
        ("the sampler on or off changes the step by less than 1%", *gate_overhead(plan, records, "sampler", True,
                                                                                    False)),
        ("profiles summarize on the machine", *gate_profiles(plan, run["profiles"])),
        ("the launch call is timed in every configuration", *gate_launch(cells)),
        ("the bandwidth probe and collectives benchmark run", *gate_machine(plan, run["manifest"])),
        ("the probe, copy-back and self-deletion work", *gate_path(pod)),
    ]
    return out


def _repeat_note(folder: Path, job: str) -> str:
    """What a failed check means under the one-repeat rule: a repeat, or nothing if this run is the repeat."""
    mine = json.loads((folder / job / "manifest.json").read_text())
    for path in sorted(folder.glob("*/manifest.json")):
        other = json.loads(path.read_text())
        if (path.parent.name != job and (other.get("pod_type"), other.get("run")) == (mine.get("pod_type"), mine.get("run"))
                and (other.get("started_utc") or "") < (mine.get("started_utc") or "")):
            return f"this run already repeats {path.parent.name}, so there is no further repeat"
    return "repeat this run once on a new pod"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--stage", choices=sorted(STAGES), default="l1")
    args = parser.parse_args(argv)
    _plan, folder, saved = STAGES[args.stage]
    if args.stage in CHECKED and not (args.data / folder / args.job / "manifest.json").is_file():
        raise SystemExit(f"{folder}/{args.job} has no manifest, so nothing is decided: check the name. "
                         "A run that did not finish follows the README's table, not this check")
    if job_files(args.data, args.job, folder)[2]:
        print("note: no pod finished, so these gates read the last failed pod's partial copy")
    results = gates(args.data, args.job, args.stage)
    for name, ok, detail in results:
        print(f"{'pass' if ok else 'FAIL'}: {name}")
        if args.stage in CHECKED:
            print("\n".join(f"  {p}" for p in detail["failed"]) if not ok else "  no repeat")
            if not ok:
                print("  " + (_repeat_note(args.data / folder, args.job) if args.stage == "run"
                              else "a run on another machine is not repeated (change 18)"))
    target = args.data / "raw" / args.job / saved
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps([{"gate": n, "pass": ok, "detail": d} for n, ok, d in results], indent=1,
                                 sort_keys=True, default=str) + "\n")
    return 0 if all(ok for _n, ok, _d in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
