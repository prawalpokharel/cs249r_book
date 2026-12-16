#!/usr/bin/env python3
"""Apply the follow-up's span definitions to the first test's profiles.

    python paper/scripts/tp_followup/first_test_spans.py

The first test profiled every default-arm engine for 33 output tokens after its timed
trials, on every rank. The traces are in raw/<run>/profiles.tar under
paper/data/gpu-tp-decode, which is kept out of this repository. Each manifest names
every rank's trace file and marks the driver. For each such profile of a verified run,
this script runs profile_summary.py on the traces as the follow-up's pods will, and
adds the span view of the same steps:

* forward span: first kernel start to last kernel end of each graph replay, at its
  minimum over ranks per step. It is the profile's stand-in for Gm, which the plugin
  times with CUDA events around the replay.
* span over busy: forward span over forward busy time. The gap is idle time between
  kernels inside the graph. It decides which profile quantity the level check
  compares with Gm (README, Step spans).
* launch to kernel: rank 0's median time from the start of cudaGraphLaunch to the
  graph's first kernel. The profiler slows the host, so this is an upper bound.
* H: the run's measured ITL minus (forward span + Go), the follow-up's decomposition
  applied to the first test.

Profiling slows the host, so the periods in these profiles are not step times. Only
GPU-side quantities are used. Output: first-test-spans.csv in the follow-up's data
folder, one row per run, configuration and batch.

The largest traces are about 1 GB of JSON. Each is first reduced, line by line, to the
events profile_summary.py reads (kernels, copies, memsets and graph launches), which
gives the same summary in far less memory. The rank in each trace's header is checked
against the manifest's driver flag.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import shutil
import statistics
import sys
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import analyze_tp_decode as first  # noqa: E402  (the first test's analysis, imported and not changed)
import gpu_energy_protocol as protocol  # noqa: E402
import profile_summary  # noqa: E402

FIRST = HERE.parent.parent / "data" / "gpu-tp-decode"
OUT = HERE.parent.parent / "data" / "gpu-tp-followup" / "first-test-spans.csv"
LONG_TOKENS = "33"
MEMBER = re.compile(r"^[^/]+/tp(\d+)-default/b(\d+)-t33/([^/]+\.pt\.trace\.json\.gz)$")
FIELDS = ("run", "device", "workload", "tp", "batch", "ranks", "graph_steps_min", "graph_steps_max", "steps",
          "forward_busy_ms", "forward_span_ms", "span_over_busy", "outside_ms", "outside_tail_ms",
          "outside_pre_ms", "itl_ms", "h_ms", "h_share", "launch_to_kernel_us", "profile_period_ms", "error")


def reduce_trace(source: Path, target: Path) -> int | None:
    """Write the events profile_summary.py reads to ``target``. Returns the rank in the trace header."""
    rank, kept, chunk, inside = None, [], [], False
    with gzip.open(source, "rt") as handle:
        for line in handle:
            if not inside:
                if rank is None and '"distributedInfo"' in line:
                    found = re.search(r'"rank": (\d+)', line)
                    rank = int(found.group(1)) if found else None
                inside = line.lstrip().startswith('"traceEvents"')
                continue
            if line.rstrip() == "  {":
                chunk = [line]
            elif chunk:
                chunk.append(line)
                if line.rstrip() in ("  }", "  },"):
                    head = chunk[1]
                    if ('"ph": "X"' in head and any(f'"cat": "{c}"' in head for c in profile_summary.ACTIVITY)) or \
                            ("GraphLaunch" in head and '"cat": "cuda_' in head):
                        kept.append(json.loads("".join(chunk).rstrip().rstrip(",")))
                    chunk = []
    if not kept:  # not the layout this reader expects: read the whole file
        kept = [e for e in profile_summary.load(source) if e.get("cat") in profile_summary.ACTIVITY
                or "GraphLaunch" in e.get("name", "")]
    with gzip.open(target, "wt") as handle:
        json.dump({"traceEvents": kept}, handle)
    return rank


def launch_to_kernel_us(path: Path) -> float | None:
    """Median over graph launches of the time from cudaGraphLaunch's start to the graph's first kernel."""
    events = profile_summary.load(path)
    launches = {e["args"]["correlation"]: float(e["ts"]) for e in events
                if e.get("ph") == "X" and e.get("cat") in ("cuda_runtime", "cuda_driver")
                and "GraphLaunch" in e.get("name", "") and "correlation" in e.get("args", {})}
    first_kernel = {}
    for e in events:
        corr = e.get("args", {}).get("correlation")
        if e.get("ph") == "X" and e.get("cat") in profile_summary.ACTIVITY and corr in launches:
            first_kernel[corr] = min(first_kernel.get(corr, float("inf")), float(e["ts"]))
    gaps = [first_kernel[c] - launches[c] for c in first_kernel]
    return statistics.median(gaps) if gaps else None


def run_itl(run: dict, plan: dict) -> dict:
    """The run's mean decode step per configuration id, from the first test's own trial filter."""
    out = {}
    for config in plan["configs"]:
        trials = first.good_trials(run, config)
        if len(trials) >= first.MIN_GOOD_TRIALS:
            out[config["id"]] = statistics.fmean(t["step_ms"] for t in trials)
    return out


def profile_rows(run: dict, plan: dict, tar_path: Path, work: Path) -> list[dict]:
    manifest = run["manifest"]
    device, workload = manifest["device_key"], manifest["workload"]
    files = {}  # (tp, batch) -> {file name: driver}
    for engine in manifest.get("engines", []):
        if engine.get("arm") != "default":
            continue
        for batch, entry in (engine.get("profile") or {}).items():
            ranks = (entry.get(LONG_TOKENS) or {}).get("ranks") or []
            if ranks:
                files[(engine["tp"], int(batch))] = {r["file"]: bool(r.get("driver")) for r in ranks}
    wanted = {name for group in files.values() for name in group}
    folder = work / run["name"]
    with tarfile.open(tar_path, "r|") as tar:
        for member in tar:
            match = MEMBER.match(member.name)
            if match and member.isfile() and match.group(3) in wanted:
                target = folder / f"tp{match.group(1)}-b{match.group(2)}" / match.group(3)
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, open(target, "wb") as sink:
                    shutil.copyfileobj(source, sink)
    itl = run_itl(run, plan)
    rows = []
    for (tp, batch), group in sorted(files.items()):
        row = {"run": run["name"], "device": device, "workload": workload, "tp": tp, "batch": batch,
               "ranks": len(group), "error": ""}
        # profile_summary.py reads the rank from the file name, as the plugin names its traces.
        driver = [name for name, is_driver in group.items() if is_driver]
        others = sorted((name for name, is_driver in group.items() if not is_driver),
                        key=lambda name: int(name.split("_")[1].split(".")[0]))
        named = folder / f"tp{tp}-b{batch}" / "by-rank"
        named.mkdir(parents=True, exist_ok=True)
        paths = []
        for rank, name in enumerate(driver + others):
            source = folder / f"tp{tp}-b{batch}" / name
            if not source.exists():
                row["error"] = f"{name} is not in profiles.tar"
                break
            paths.append(named / f"rank{rank}.json.gz")
            header_rank = reduce_trace(source, paths[-1])
            source.unlink()
            if rank == 0 and header_rank not in (None, 0):
                row["error"] = f"the driver's trace says rank {header_rank}"
        if len(driver) != 1:
            row["error"] = f"{len(driver)} driver traces"
        if row["error"]:
            rows.append(row)
            continue
        summary = profile_summary.summarize(paths)
        counts = summary.get("graph_steps_by_rank", {})
        row.update(graph_steps_min=min(counts.values(), default=None), graph_steps_max=max(counts.values(),
                                                                                           default=None),
                   steps=summary.get("steps"), forward_busy_ms=summary.get("forward_busy_ms"),
                   forward_span_ms=summary.get("forward_span_min_ms"), outside_ms=summary.get("outside_ms"),
                   outside_tail_ms=summary.get("outside_tail_ms"), outside_pre_ms=summary.get("outside_pre_ms"),
                   profile_period_ms=summary.get("period_ms"), error=summary.get("error", ""))
        if row["forward_busy_ms"] and row["forward_span_ms"]:
            row["span_over_busy"] = row["forward_span_ms"] / row["forward_busy_ms"]
        row["launch_to_kernel_us"] = launch_to_kernel_us(paths[0])
        row["itl_ms"] = itl.get(first.configs_id(device, workload, tp, batch))
        if row["itl_ms"] is not None and row["forward_span_ms"] is not None and row["outside_ms"] is not None:
            row["h_ms"] = row["itl_ms"] - (row["forward_span_ms"] + row["outside_ms"])
            row["h_share"] = row["h_ms"] / row["itl_ms"]
        rows.append(row)
        shutil.rmtree(named)
    shutil.rmtree(folder, ignore_errors=True)
    return rows


def _cell(value) -> str:
    if value is None:
        return ""
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", type=Path, default=FIRST, help="the first test's data folder")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", help="a regular expression on run names")
    args = parser.parse_args(argv)
    if args.only and args.out == OUT:
        parser.error("--only gives part of the table, so it needs --out")
    missing = [p.parent.name for p in sorted((args.first / "runs").glob("*/manifest.json"))
               if not (p.parent / "trials.jsonl").exists()
               or not (args.first / "raw" / p.parent.name / "profiles.tar").exists()]
    if missing and not args.only:  # a checkout without the raw data would replace the table with an empty one
        print(f"{len(missing)} runs have no raw data ({missing[0]}, ...), which is not in this repository. "
              "Nothing was written.", file=sys.stderr)
        return 1
    plan_path = args.first / "plan.json"
    plan = json.loads(plan_path.read_text())
    runs, _excluded = first.load_runs(args.first, plan, protocol.sha256_file(plan_path))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for run in runs:
            tar_path = args.first / "raw" / run["name"] / "profiles.tar"
            if (args.only and not re.search(args.only, run["name"])) or not tar_path.exists():
                continue
            rows += profile_rows(run, plan, tar_path, Path(tmp))
            print(f"{run['name']}: {sum(r['run'] == run['name'] for r in rows)} profiles", flush=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _cell(row.get(k)) for k in FIELDS})
    args.out.write_text(buffer.getvalue())
    ratios = defaultdict(list)
    for row in rows:
        if row.get("span_over_busy") is not None and row["tp"] > 1:
            ratios[row["device"]].append(row["span_over_busy"])
    for device, values in sorted(ratios.items()):
        print(f"{device}: span over busy {min(values):.3f} to {max(values):.3f} over {len(values)} multi-rank "
              f"profiles, {sum(abs(v - 1) <= 0.05 for v in values)} within 5%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
