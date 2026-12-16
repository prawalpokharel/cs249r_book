#!/usr/bin/env python3
"""Compare the extra runs on other machines with the declared runs (README, change 18).

    python paper/scripts/tp_followup/other_machines.py [--check]

The two declared runs of A100 and of H200 each had one machine. other-runs/ has one more run
of both types on a machine with other GPUs. This script puts each extra run next to the
declared runs, in other_machines.csv. It gives no verdict. analyze.py decides every verdict
and does not read other-runs/.

Each row is one quantity, for a configuration (T, H, G, W and the timed step) or for the
F1 cell (the fixed cost a, its parts and the host share):

* run1, run2: the declared runs that the analysis uses.
* declared_spread: their difference, which is how much two runs on one machine differ.
* other: the extra run.
* other_minus_declared: the extra run less the mean of the declared runs.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402

FOLDER, OUTPUT = "other-runs", "other_machines.csv"
COLUMNS = ["pod_type", "other_run", "quantity", "config", "run1", "run2", "declared_spread", "other",
           "other_minus_declared"]
STEP = {"itl_ms": "itl", "t_ms": "t", "h_ms": "h", "g_ms": "g", "w_ms": "w"}
CELL = ("a_ms", "a_h_ms", "a_g_ms", "share", "a_h_launch_ms", "share_launch")


def quantities(plan: dict, run: dict, predictions: dict) -> tuple[dict, list[str]]:
    """{(quantity, configuration or "f1"): value} of one run, and the checks it failed."""
    cells = analyze.collect(plan, [run])[(run["pod_type"], run["run"])]
    values = {(name, cid): cell[key] for cid, cell in cells.items() for name, key in STEP.items()}
    share = analyze.host_share(plan, cells, predictions, "v064", "llama31_8b", 1, gates=False) or {}
    values.update({(name, "f1"): share.get(name) for name in CELL})
    return values, analyze.run_problems(plan, cells, predictions)


def compare(root: Path) -> tuple[str, str]:
    """The text of other_machines.csv, and a report."""
    plan_path = root / "plan.json"
    plan, plan_sha = json.loads(plan_path.read_text()), analyze.protocol.sha256_file(plan_path)
    predictions = {r["id"]: r for r in csv.DictReader(io.StringIO((root / "predictions.csv").read_text()))}
    declared, _excluded, _notes = analyze.load_runs(root, plan, plan_sha, predictions)
    rows, report = [], []
    folder = root / FOLDER
    for run_dir in sorted(p for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []:
        run, problems, _ = analyze.load_run(run_dir, plan, plan_sha)
        if run is None:
            report.append(f"{run_dir.name}: left out, {'; '.join(problems)}")
            continue
        pod = run["pod_type"]
        mates = {r["run"]: r for r in declared if r["pod_type"] == pod}
        gpus = analyze.gpu_ids(run["manifest"])
        shared = [r["name"] for r in mates.values() if gpus & analyze.gpu_ids(r["manifest"])]
        if shared or not gpus:
            report.append(f"{run_dir.name}: left out, " + (f"it has GPUs of {', '.join(shared)}" if shared
                                                           else "its GPUs are not recorded"))
            continue
        values, failed = quantities(plan, run, predictions)
        others = {index: quantities(plan, r, predictions)[0] for index, r in mates.items()}
        report.append(f"{run_dir.name}: {pod} on other GPUs than the declared runs. Checks: "
                      + ("passed" if not failed else "failed, " + "; ".join(failed)))
        for (name, config), value in values.items():
            one, two = (others.get(i, {}).get((name, config)) for i in (1, 2))
            known = [v for v in (one, two) if v is not None]
            rows.append({"pod_type": pod, "other_run": run_dir.name, "quantity": name, "config": config, "run1": one,
                         "run2": two, "declared_spread": abs(one - two) if len(known) == 2 else None, "other": value,
                         "other_minus_declared": None if value is None or not known else value - sum(known) / len(known)})
    return analyze._csv(rows, COLUMNS), "\n".join(report) or f"no runs in {FOLDER}/"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=analyze.DATA)
    parser.add_argument("--check", action="store_true", help=f"fail if the written {OUTPUT} differs")
    args = parser.parse_args(argv)
    text, report = compare(args.data)
    target = args.data / OUTPUT
    if args.check:
        if not target.exists() or target.read_text() != text:
            print(f"stale: {OUTPUT}", file=sys.stderr)
            return 1
        return 0
    target.write_text(text)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
